"""LangChain tools for catalog, recommendations, and purchase."""

import ast
import json
import os
from typing import Any

from langchain_core.tools import tool
from sqlalchemy import text

from .database import db, engine


@tool
def get_albums_by_artist(artist: str):
    """Get albums by an artist."""
    return db.run(
        f"""
        SELECT Album.Title, Artist.Name
        FROM Album
        JOIN Artist ON Album.ArtistId = Artist.ArtistId
        WHERE Artist.Name LIKE '%{artist}%';
        """,
        include_columns=True,
    )


@tool
def get_tracks_by_artist(artist: str):
    """Get songs by an artist (or similar artists)."""
    return db.run(
        f"""
        SELECT
            Track.TrackId,
            Track.Name AS SongName,
            Artist.Name AS ArtistName,
            Album.Title AS AlbumTitle,
            Track.UnitPrice AS UnitPrice
        FROM Track
        JOIN Album ON Track.AlbumId = Album.AlbumId
        JOIN Artist ON Album.ArtistId = Artist.ArtistId
        WHERE Artist.Name LIKE '%{artist}%';
        """,
        include_columns=True,
    )


@tool
def get_current_customer_info():
    """Look up customer info given their ID. ALWAYS make sure you have the customer ID before invoking this."""
    return db.run(
        f"SELECT * FROM Customer WHERE CustomerID = {os.getenv('MUSIC_SHOP_CUSTOMER_ID')};"
    )


@tool
def search_tracks_for_purchase(
    artist_contains: str = "",
    title_contains: str = "",
    album_contains: str = "",
    limit: int = 50,
):
    """Search the catalog for tracks to buy. Use album_contains for album titles, artist_contains for artist names, title_contains for song titles. Results include TrackId and UnitPrice."""
    lim = max(1, min(int(limit), 100))
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if artist_contains.strip():
        clauses.append("Artist.Name LIKE :artist_like")
        params["artist_like"] = f"%{artist_contains.strip()}%"
    if title_contains.strip():
        clauses.append("Track.Name LIKE :title_like")
        params["title_like"] = f"%{title_contains.strip()}%"
    if album_contains.strip():
        clauses.append("Album.Title LIKE :album_like")
        params["album_like"] = f"%{album_contains.strip()}%"
    if not clauses:
        return "Provide artist_contains, album_contains, and/or title_contains to search the catalog."
    where_sql = " AND ".join(clauses)
    sql = text(
        f"""
        SELECT Track.TrackId, Track.Name AS TrackName, Album.Title AS AlbumTitle,
               Artist.Name AS ArtistName, Track.UnitPrice
        FROM Track
        JOIN Album ON Track.AlbumId = Album.AlbumId
        JOIN Artist ON Album.ArtistId = Artist.ArtistId
        WHERE {where_sql}
        ORDER BY Artist.Name, Track.Name
        LIMIT :lim
        """
    )
    params["lim"] = lim
    with engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return json.dumps([dict(r) for r in rows], default=str)


@tool
def propose_purchase_cart(track_ids: list[int]) -> str:
    """After catalog search, record the customer's final TrackIds to buy. Requires at least one valid catalog TrackId."""
    if not track_ids:
        return json.dumps(
            {
                "ok": False,
                "error": "Select at least one TrackId from the search results.",
            }
        )
    seen: set[int] = set()
    ordered: list[int] = []
    for raw in track_ids:
        t = int(raw)
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    with engine.connect() as conn:
        valid: list[int] = []
        for t in ordered:
            if conn.execute(
                text("SELECT 1 FROM Track WHERE TrackId = :tid"), {"tid": t}
            ).first():
                valid.append(t)
    if not valid:
        return json.dumps(
            {"ok": False, "error": "None of those TrackIds exist in the catalog."}
        )
    return json.dumps({"ok": True, "track_ids": valid})


@tool
def create_invoice_with_lines(track_ids: list[int]) -> str:
    """Persist a new Invoice and InvoiceLine rows for MUSIC_SHOP_CUSTOMER_ID. One line per track, quantity 1, UnitPrice from the Track row. Only call after explicit customer approval."""
    raw_cid = os.getenv("MUSIC_SHOP_CUSTOMER_ID")
    if not raw_cid:
        return "MUSIC_SHOP_CUSTOMER_ID is not set."
    customer_id = int(raw_cid)
    if not track_ids:
        return "No tracks to invoice."
    seen: set[int] = set()
    deduped: list[int] = []
    for raw in track_ids:
        t = int(raw)
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    with engine.begin() as conn:
        cust = (
            conn.execute(
                text(
                    "SELECT Address, City, State, Country, PostalCode FROM Customer WHERE CustomerId = :cid"
                ),
                {"cid": customer_id},
            )
            .mappings()
            .first()
        )
        if not cust:
            return "Customer not found."
        line_items: list[tuple[int, float, str]] = []
        if deduped:
            rows = conn.execute(
                text(
                    f"SELECT TrackId, UnitPrice, Name FROM Track WHERE TrackId IN ({','.join([':tid'+str(i) for i in range(len(deduped))])})"
                ),
                {f"tid{i}": tid for i, tid in enumerate(deduped)},
            ).fetchall()
            track_info = {row[0]: (float(row[1]), str(row[2])) for row in rows}
            for tid in deduped:
                info = track_info.get(tid)
                if info:
                    price, name = info
                    line_items.append((int(tid), price, name))
        if not line_items:
            return "No valid TrackIds."
        total = sum(p for _, p, _ in line_items)
        max_inv = conn.execute(
            text("SELECT COALESCE(MAX(InvoiceId), 0) FROM Invoice")
        ).scalar()
        new_invoice_id = int(max_inv) + 1
        conn.execute(
            text(
                """
                INSERT INTO Invoice (
                    InvoiceId, CustomerId, InvoiceDate,
                    BillingAddress, BillingCity, BillingState, BillingCountry, BillingPostalCode,
                    Total
                ) VALUES (
                    :iid, :cid, datetime('now'),
                    :ba, :bc, :bs, :bco, :bp,
                    :total
                )
                """
            ),
            {
                "iid": new_invoice_id,
                "cid": customer_id,
                "ba": cust["Address"] or "",
                "bc": cust["City"] or "",
                "bs": cust["State"] or "",
                "bco": cust["Country"] or "",
                "bp": cust["PostalCode"] or "",
                "total": total,
            },
        )
        max_line = conn.execute(
            text("SELECT COALESCE(MAX(InvoiceLineId), 0) FROM InvoiceLine")
        ).scalar()
        next_line = int(max_line)
        for track_id, unit_price, _ in line_items:
            next_line += 1
            conn.execute(
                text(
                    """
                    INSERT INTO InvoiceLine (InvoiceLineId, InvoiceId, TrackId, UnitPrice, Quantity)
                    VALUES (:lid, :iid, :tid, :up, 1)
                    """
                ),
                {
                    "lid": next_line,
                    "iid": new_invoice_id,
                    "tid": track_id,
                    "up": unit_price,
                },
            )
    return (
        f"Invoice {new_invoice_id} created with {len(line_items)} line(s). "
        f"Total charged: ${total:.2f}"
    )


@tool
def get_top_genres():
    """Get the top genres from the current customers playlists using the PlaylistTrack table."""
    genres = db.run(
        f"""
        select 
            genre.name,
            count(*) as total_tracks 
        from invoice
        join invoiceline on invoice.invoiceid = invoiceline.invoiceid
        join track on invoiceline.trackid = track.trackid
        join genre on track.genreid = genre.genreid
        where invoice.customerid = {os.getenv('MUSIC_SHOP_CUSTOMER_ID')}
        group by genre.name
        order by 2 desc
        limit 3;
        """,
        include_columns=True,
    )
    if not genres:
        return []
    rows = ast.literal_eval(genres)
    return [row["Name"] for row in rows]


@tool
def get_similar_artists(genres: list[str]):
    """Get similar artists based on the current customers genres. The genres parameter is a list of strings."""
    return db.run(
        f"""
    with 

    purchased_artists as (
        select 
            artist.artistid,
            count(*) as total_tracks
        from invoice
        join invoiceline on invoice.invoiceid = invoiceline.invoiceid
        join track on invoiceline.trackid = track.trackid
        join album on track.albumid = album.albumid
        join artist on album.artistid = artist.artistid
        where invoice.customerid = {os.getenv('MUSIC_SHOP_CUSTOMER_ID')}
        group by artist.artistid

    ),

    similar_artists as (
        
        select 
        
            artist.name,
            count(*) as total_tracks
        
        from track
        join album 
            on track.albumid = album.albumid
        join artist 
            on album.artistid = artist.artistid
        join genre 
            on track.genreid = genre.genreid
        left join purchased_artists 
            on artist.artistid = purchased_artists.artistid
        
        where 
            purchased_artists.artistid is null
            and genre.name in ({", ".join(f"'{g}'" for g in genres)})
        group by artist.artistid
        order by 2 desc
        limit 3
    )

    select 
        name
    from similar_artists;
    """,
        include_columns=True,
        parameters={},
    )
