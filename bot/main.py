"""FlatLens user bot.

    python -m bot.main         # USER_BOT_TOKEN in .env, models in models/demo
"""
import asyncio
import json
import logging
import os
import re
from html import escape

import numpy as np
from telegram import InlineKeyboardButton as Button, InlineKeyboardMarkup as Keyboard, InputMediaPhoto, LinkPreviewOptions, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import TelegramError
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

from bot import olx
from bot.analyze import Analyzer
from bot.render import DISTRICTS, MARKETS, heat_card, photo_card, report_text
from config import DEMO_DIR, LOG_DIR
from cv.model import NAMES
from cv.predict import P_COLS

log = logging.getLogger("flatlens")
NO_PREVIEW = LinkPreviewOptions(is_disabled=True)
MANUAL_LINE = re.compile(r"^\s*(\d{1,2})\s+(\d+(?:[.,]\d+)?)\s+(\d{1,2})\s*/\s*(\d{1,2})\s+\$?([\d ,]+)\s*\$?\s*$")
MAX_MANUAL_PHOTOS = 15
ALBUM = 10               # Telegram sends at most 10 photos in one album

HELP = """<b>FlatLens</b> checks apartment listings in Tashkent.

Send me a link to an <b>OLX apartment listing</b>. I will:
• find which photos really show the apartment
• tell its real condition by the photos: unfinished, old or fresh, and check the seller's words
• find similar apartments in the same condition and with the closest look
• give a fair price from their prices

Other ways:
/examples – saved listings, work without OLX
/manual – enter an apartment yourself
or send one photo of a room

All models are ours, trained from scratch on 29,131 Tashkent listings and 219,655 photos."""
DESCRIPTION = ("Send a link to an OLX apartment in Tashkent. FlatLens reads the real condition from the photos (unfinished, "
               "old or fresh), checks the seller's words, finds similar apartments in the same condition and gives a fair price.")
SHORT_DESCRIPTION = "Real condition by photos and a fair price for Tashkent apartments on OLX."


class State:
    analyzer: Analyzer = None
    lock: asyncio.Lock = None


async def run_model(fn, *args):
    """One model call at a time, outside the event loop, so the bot keeps answering."""
    async with State.lock:
        return await asyncio.to_thread(fn, *args)


# ---- report

async def send_report(update, context, row, photos, status):
    await status.edit_text("🔍 Looking at the photos and comparing prices...")
    r = await run_model(State.analyzer.run, row, photos)
    chat = update.effective_chat
    context.user_data["last"] = r
    if r.photos:
        await chat.send_photo(photo_card(r))
    buttons = []
    if r.photos:
        buttons.append([Button("🔥 What did the network look at? (every photo)", callback_data="heat")])
    await chat.send_message(report_text(r), parse_mode=ParseMode.HTML, link_preview_options=NO_PREVIEW,
                            reply_markup=Keyboard(buttons) if buttons else None)
    await status.delete()


async def on_link(update: Update, context: ContextTypes.DEFAULT_TYPE, lid: int):
    status = await update.message.reply_text("⏳ Reading the listing from OLX...")
    try:
        row, photos = await asyncio.to_thread(olx.load, lid)
        await send_report(update, context, row, photos, status)
    except olx.ListingError as e:
        await status.edit_text(f"⚠️ {e}")


async def on_heat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.callback_query.answer()
    r = context.user_data.get("last")
    if r is None:
        await update.effective_chat.send_message("Send the link again, please: I do not remember this listing any more.")
        return
    chat = update.effective_chat
    status = await chat.send_message(f"🔥 Drawing Grad-CAM for {len(r.photos)} photos...")
    cards = await run_model(heat_cards, r)
    for k in range(0, len(cards), ALBUM):
        part = cards[k:k + ALBUM]
        if len(part) == 1:
            await chat.send_photo(part[0])
        else:
            await chat.send_media_group([InputMediaPhoto(card) for card in part])
    await status.delete()


def heat_cards(r):
    """Grad-CAM of every photo of the listing, for the class the network chose."""
    p = r.table[P_COLS].values
    cards = []
    for i, photo in enumerate(r.photos):
        c = int(p[i].argmax())
        cards.append(heat_card(photo, State.analyzer.photo_model.heatmap(photo, c), c, p[i, c], number=i + 1))
    return cards


# ---- saved examples

def example_row(folder):
    return olx.to_row(json.loads((folder / "offer.json").read_text(encoding="utf-8")))


async def on_examples(update: Update, context: ContextTypes.DEFAULT_TYPE):
    folders = sorted((DEMO_DIR / "examples").glob("*"))
    rows = []
    for f in folders:
        x = example_row(f).iloc[0]
        rows.append([Button(f"{x.rooms}-room, {x.area_m2:g} m², {DISTRICTS.get(x.district, x.district)}, ${x.price_usd:,.0f}",
                            callback_data=f"ex|{f.name}")])
    await update.message.reply_text("Saved listings from the test set:", reply_markup=Keyboard(rows))


async def on_example(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.callback_query.answer()
    folder = DEMO_DIR / "examples" / update.callback_query.data.split("|")[1]
    status = await update.effective_chat.send_message("⏳ Opening the saved listing...")
    row = example_row(folder)
    await update.effective_chat.send_message(f'<a href="{escape(row.url.iloc[0])}">{escape(row.title.iloc[0])}</a>',
                                             parse_mode=ParseMode.HTML, link_preview_options=NO_PREVIEW)
    await send_report(update, context, row, [p.read_bytes() for p in sorted(folder.glob("*.jpg"))], status)


# ---- manual input

async def on_manual(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["manual"] = {"photos": []}
    names = list(DISTRICTS.items())
    rows = [[Button(en, callback_data=f"md|{i + j}") for j, (_, en) in enumerate(names[i:i + 2])] for i in range(0, len(names), 2)]
    await update.message.reply_text("District?", reply_markup=Keyboard(rows))


async def on_manual_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    m = context.user_data.get("manual")
    if m is None:
        await q.edit_message_text("Start again with /manual")
        return
    kind, value = q.data.split("|")
    if kind == "md":
        m["district"] = list(DISTRICTS)[int(value)]
        await q.edit_message_text(f"District: {DISTRICTS[m['district']]}. Building?", reply_markup=Keyboard(
            [[Button("New building", callback_data="mm|new"), Button("Secondary", callback_data="mm|secondary")]]))
    elif kind == "mm":
        m["market"] = value
        await q.edit_message_text(
            f"{DISTRICTS[m['district']]}, {MARKETS[value]}.\n\nNow send one line:\n<b>rooms  area  floor/floors  price in $</b>\n"
            "for example:  <code>2 60 3/9 72000</code>", parse_mode=ParseMode.HTML)
    elif kind == "mgo":
        context.user_data.pop("manual")
        status = await update.effective_chat.send_message("⏳ One moment...")
        try:
            await send_report(update, context, manual_row(m), m["photos"], status)
        except olx.ListingError as e:
            await status.edit_text(f"⚠️ {e}")


def manual_row(m):
    raw = {"id": 0, "url": "", "title": "", "description": "", "created_time": "", "last_refresh_time": "", "business": False,
           "district_id": 0, "district": m["district"], "price_usd": m["price"], "n_photos": len(m["photos"]), "photo_urls": "",
           "number_of_rooms": m["rooms"], "total_area": m["area"], "floor": m["floor"], "total_floors": m["floors"]}
    for c in ("total_living_area", "kitchen_area", "ceiling_height", "repairs", "house_type", "year_of_construction_sale",
              "layout", "wc", "furnished"):
        raw[c] = None
    raw["type_of_market"] = {"new": "Новостройки", "secondary": "Вторичный рынок"}[m["market"]]
    return olx.to_row(raw)


async def on_manual_line(update, context, match):
    m = context.user_data["manual"]
    rooms, area, floor, floors, price = match.groups()
    m.update(rooms=int(rooms), area=float(area.replace(",", ".")), floor=int(floor), floors=int(floors),
             price=float(re.sub(r"[ ,]", "", price)))
    try:
        manual_row(m)
    except olx.ListingError as e:
        await update.message.reply_text(f"⚠️ {e}\nSend the line again.")
        return
    await update.message.reply_text(
        "Now send the photos of the apartment, then press the button.",
        reply_markup=Keyboard([[Button("✅ Check", callback_data="mgo|")]]))


# ---- photos and text

async def read_photo(message):
    f = await (message.photo[-1] if message.photo else message.document).get_file()
    return bytes(await f.download_as_bytearray())


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    m = context.user_data.get("manual")
    data = await read_photo(update.message)
    if m is not None and "price" in m:
        if len(m["photos"]) < MAX_MANUAL_PHOTOS:
            m["photos"].append(data)
        if len(m["photos"]) == 1 or not update.message.media_group_id:
            await update.message.reply_text("Got it. Send more, or press Check.",
                                            reply_markup=Keyboard([[Button("✅ Check", callback_data="mgo|")]]))
        return
    await update.effective_chat.send_action(ChatAction.TYPING)
    images, table, _, _ = await run_model(State.analyzer.look, [data])
    if not images:
        await update.message.reply_text("⚠️ I cannot open this picture.")
        return
    p = table[P_COLS].values[0]
    c = int(p.argmax())
    cam = await run_model(State.analyzer.photo_model.heatmap, images[0], c)
    lines = [f"{NAMES[k]}: {p[k]:.0%}" for k in np.argsort(-p)]
    await update.message.reply_photo(heat_card(images[0], cam, c, p[c]), caption="\n".join(lines))


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    lid = olx.listing_id(text)
    if lid is not None:
        context.user_data.pop("manual", None)
        await on_link(update, context, lid)
        return
    m = context.user_data.get("manual")
    if m is not None and "market" in m:
        match = MANUAL_LINE.match(text)
        if match:
            await on_manual_line(update, context, match)
        else:
            await update.message.reply_text("Please send:  rooms area floor/floors price,  for example  2 60 3/9 72000")
        return
    if "olx.uz" in text:
        await update.message.reply_text("This OLX link is not a listing. Open an apartment and copy its link "
                                        "(it ends with ...-IDxxxxx.html).")
    elif re.search(r"https?://", text):
        await update.message.reply_text("I only understand links from olx.uz. You can also use /manual.")
    else:
        await on_start(update, context)


async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.pop("manual", None)
    await update.message.reply_text(HELP, parse_mode=ParseMode.HTML, link_preview_options=NO_PREVIEW)


async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
    log.error("Error while handling an update", exc_info=context.error)
    if isinstance(update, Update) and update.effective_chat and not isinstance(context.error, TelegramError):
        await update.effective_chat.send_message("⚠️ Something went wrong with this one. Please try another listing.")


async def on_ready(app):
    State.lock = asyncio.Lock()
    await app.bot.set_my_commands([("start", "What FlatLens does"), ("examples", "Saved listings"),
                                   ("manual", "Enter an apartment by hand")])
    await app.bot.set_my_description(DESCRIPTION)
    await app.bot.set_my_short_description(SHORT_DESCRIPTION)
    log.info("Bot @%s is ready", app.bot.username)


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO,
                        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / "user_bot.log", encoding="utf-8")])
    logging.getLogger("httpx").setLevel(logging.WARNING)       # its log lines contain the token
    token = os.getenv("USER_BOT_TOKEN")
    if not token:
        raise SystemExit("USER_BOT_TOKEN is empty, see .env.example")
    log.info("Loading models from %s", DEMO_DIR)
    State.analyzer = Analyzer()
    app = (Application.builder().token(token).concurrent_updates(True).post_init(on_ready)
           .connect_timeout(20).read_timeout(40).write_timeout(60).media_write_timeout(90).build())
    app.add_handler(CommandHandler(["start", "help"], on_start))
    app.add_handler(CommandHandler("examples", on_examples))
    app.add_handler(CommandHandler("manual", on_manual))
    app.add_handler(CallbackQueryHandler(on_heat, pattern="^heat$"))
    app.add_handler(CallbackQueryHandler(on_example, pattern=r"^ex\|"))
    app.add_handler(CallbackQueryHandler(on_manual_button, pattern=r"^m(d|m|go)\|"))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    app.run_polling(bootstrap_retries=5)


if __name__ == "__main__":
    main()
