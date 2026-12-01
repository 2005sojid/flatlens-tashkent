"""Telegram bot for labeling apartment photos (in Russian).

    python -m labeling.bot                 # main round
    python -m labeling.bot --batch pilot   # pilot round

LABEL_BOT_TOKEN in .env. With LABEL_BOT_PASSWORD new users send /start <password>.
Photos are uploaded once to a private channel (add the bot there as an admin) and then sent by file_id: much faster.
"""
import argparse
import asyncio
import logging
import os
import sys
import time

from telegram import InlineKeyboardButton as Button, InlineKeyboardMarkup, InputMediaPhoto, Update
from telegram.error import RetryAfter
from telegram.ext import Application, CallbackQueryHandler, ChatMemberHandler, CommandHandler, ContextTypes

import labeling.db as db
from config import LOG_DIR, PHOTOS_DIR
from labeling.export import backup
from labeling.classes import CLASSES, EXAMPLE_NOTES, EXAMPLES, RULES, UNSURE

LOG_DIR.mkdir(parents=True, exist_ok=True)
handlers = [logging.FileHandler(LOG_DIR / "bot.log", encoding="utf-8")]
if sys.stderr:   # no console when started by autostart (pythonw)
    handlers.append(logging.StreamHandler())
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO, handlers=handlers)
logging.getLogger("httpx").setLevel(logging.WARNING)

con = db.connect()
BATCH = os.getenv("LABEL_BOT_BATCH", "main")
PASSWORD = os.getenv("LABEL_BOT_PASSWORD", "")
BACKUP_MIN = 30
UPLOAD_PAUSE = 3        # s between uploads to the cache channel (Telegram allows ~20 messages a minute in a chat)
SHARED = False          # main round: photos are shared between annotators (set in main())


def label_keyboard(photo):
    def b(text, label):
        return Button(text, callback_data=f"l|{photo}|{label}")

    return InlineKeyboardMarkup([
        [b("0 · Не квартира", 0), b("1 · Без отделки", 1)],
        [b("2 · Старый", 2), b("3 · Свежий ремонт", 3)],
        [b("❓ Не понятно", UNSURE), Button("↩ Назад", callback_data="undo"),
         Button("📖 Примеры", callback_data="examples")],
    ])


def examples_keyboard():
    rows = [[Button(f"{c} · {name}", callback_data=f"ex|{c}")] for c, name in CLASSES.items()]
    rows.append([Button("▶ Продолжить разметку", callback_data="go")])
    return InlineKeyboardMarkup(rows)


async def show_photo(update: Update, photo=None, edit=True):
    """Show `photo` (or the next unlabeled one) by editing the current message or sending a new one."""
    user_id = update.effective_user.id
    if photo is None:
        photo, _ = db.next_photo(con, user_id, BATCH)
    chat = update.effective_chat

    if photo is None:
        done, total = db.progress(con, user_id, BATCH)
        if SHARED and db.round_left(con, BATCH):
            text = (f"Ты разметил {done} фото, спасибо! 🎉\nСвободных фото сейчас нет: остальные у других "
                    f"разметчиков. Загляни через полчаса (кнопка ниже) — что не доделают, вернётся к тебе.")
            markup = InlineKeyboardMarkup([[Button("▶ Проверить ещё", callback_data="go")]])
        else:
            text = f"Готово! Размечено {done} 🎉\nСпасибо! /stats — общий прогресс."
            markup = None
        if edit and update.callback_query and update.callback_query.message.photo:
            await update.callback_query.edit_message_caption(text, reply_markup=markup)
        else:
            await chat.send_message(text, reply_markup=markup)
        return

    db.mark_shown(con, photo, user_id)
    done, total = db.progress(con, user_id, BATCH)
    caption = (f"Твоих: {done} · осталось в раунде: {db.round_left(con, BATCH)}" if SHARED
               else f"Фото {done + 1}/{total}")
    fid = db.file_id(con, photo)
    media = fid or (PHOTOS_DIR / photo).read_bytes()
    if edit and update.callback_query and update.callback_query.message.photo:
        msg = await update.callback_query.edit_message_media(
            InputMediaPhoto(media, caption=caption), reply_markup=label_keyboard(photo))
    else:
        msg = await chat.send_photo(media, caption=caption, reply_markup=label_keyboard(photo))
    if not fid:   # telegram keeps the file, next time send by id (faster)
        db.save_file_id(con, photo, msg.photo[-1].file_id)


async def warmup(app: Application):
    """Upload photos that Telegram doesn't have yet, so labeling never waits for an upload."""
    photos = [p for (p,) in con.execute("""SELECT photo FROM photos WHERE file_id IS NULL
                                           AND batch IN (?, 'examples')""", (BATCH,))]
    chat_id = os.getenv("LABEL_BOT_CACHE_CHAT") or db.get_setting(con, "cache_chat")
    if not photos:
        return
    if not chat_id:
        logging.info("No cache channel: %d photos will be uploaded on first view", len(photos))
        return
    logging.info("Uploading %d photos to the cache channel (~%d min)...", len(photos), len(photos) * UPLOAD_PAUSE // 60)
    failed = 0
    for i, photo in enumerate(photos):
        if db.file_id(con, photo):      # somebody has already seen it, Telegram has it
            continue
        for _ in range(5):
            try:
                msg = await app.bot.send_photo(chat_id, (PHOTOS_DIR / photo).read_bytes(), disable_notification=True)
                db.save_file_id(con, photo, msg.photo[-1].file_id)
                break
            except RetryAfter as e:     # Telegram's flood control: wait as long as it asks, then retry
                await asyncio.sleep(_seconds(e.retry_after) + 1)
            except Exception as e:      # one failed upload must not stop the bot
                logging.warning("Upload of %s failed: %s", photo, e)
                failed += 1
                break
        await asyncio.sleep(UPLOAD_PAUSE)
        if i % 250 == 0:
            logging.info("Uploaded %d/%d", i, len(photos))
    logging.info("Upload finished, %d failed (they are uploaded on first view)", failed)


def _seconds(t):
    return t.total_seconds() if hasattr(t, "total_seconds") else float(t)


async def on_added_to_channel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """The bot was made admin of a channel: use it as the photo cache."""
    m = update.my_chat_member
    if m.chat.type == "channel" and m.new_chat_member.status == "administrator":
        db.set_setting(con, "cache_chat", m.chat.id)
        logging.info("Cache channel set: %s", m.chat.title)
        start_warmup(context.application)


def start_warmup(app: Application):
    global warmup_task   # keep a reference, otherwise the task can be garbage collected
    warmup_task = asyncio.create_task(warmup(app))   # in the background, the bot answers right away


async def start_background(app: Application):
    global backup_task
    start_warmup(app)
    backup_task = asyncio.create_task(backup_loop())


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    logging.error("Error while handling an update", exc_info=context.error)
    if isinstance(update, Update) and update.effective_chat:
        try:
            await update.effective_chat.send_message("Telegram не ответил вовремя, нажми ещё раз или /start.",
                                                     reply_markup=InlineKeyboardMarkup(
                                                         [[Button("▶ Продолжить", callback_data="go")]]))
        except Exception:
            pass


async def run_backup():
    report = await asyncio.to_thread(backup)          # does not block the bot
    logging.info("Backup: %s", report)


async def backup_loop():
    await asyncio.sleep(60)
    while True:
        try:
            await run_backup()
        except Exception:                               # the loop must survive anything
            logging.exception("Backup failed")
        await asyncio.sleep(BACKUP_MIN * 60)


async def on_stop(app: Application):
    await run_backup()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not db.get_user(con, user.id):
        if PASSWORD and context.args != [PASSWORD]:
            await update.message.reply_text("Нужен пароль: /start <пароль>")
            return
        code = db.add_user(con, user.id, user.full_name)
        logging.info("New annotator %s: %s", code, user.full_name)
    await update.message.reply_html(
        "Привет! Мы размечаем фото квартир по состоянию ремонта.\n"
        "Одно фото — одно нажатие. Ошибся — жми ↩ Назад. Начать заново — /reset.\n\n" + RULES,
        reply_markup=InlineKeyboardMarkup([[Button("📖 Примеры", callback_data="examples")],
                                           [Button("▶ Начать", callback_data="go")]]))


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if SHARED:
        total = db.round_total(con, BATCH)
        done = total - db.round_left(con, BATCH)
        head = f"Раунд «{BATCH}»: {done}/{total} меток ({done / max(total, 1):.0%})"
        lines = [f"{code} {name}: {n}" for code, name, n in db.leaderboard(con, BATCH) if n]
    else:
        _, total = db.progress(con, update.effective_user.id, BATCH)
        head = f"Раунд «{BATCH}»"
        lines = [f"{code} {name}: {n}/{total}" for code, name, n in db.leaderboard(con, BATCH)]
    await update.message.reply_text(head + "\n" + "\n".join(lines))


async def rules(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_html(RULES, reply_markup=examples_keyboard())


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if SHARED:   # hundreds of labels, one wrong tap must not delete them
        await update.message.reply_text("В основном раунде сброса нет. Ошибся — жми ↩ Назад под фото "
                                        "(можно несколько раз подряд).")
        return
    done, total = db.progress(con, update.effective_user.id, BATCH)
    await update.message.reply_text(
        f"Удалить все твои метки в этом раунде ({done}/{total}) и начать заново?",
        reply_markup=InlineKeyboardMarkup([[Button("Да, удалить", callback_data="reset"),
                                            Button("Нет", callback_data="go")]]))


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not db.get_user(con, q.from_user.id):
        await q.answer("Сначала /start", show_alert=True)
        return
    data = q.data
    started = time.time()
    nothing_to_undo = data == "undo" and db.progress(con, q.from_user.id, BATCH)[0] == 0
    # answer in parallel with showing the next photo: two requests at once instead of one after another
    context.application.create_task(q.answer("Нечего отменять" if nothing_to_undo else None))

    if data.startswith("l|"):
        _, photo, label = data.split("|")
        db.save_label(con, photo, q.from_user.id, int(label))
        await show_photo(update)
        logging.info("%s labeled %s as %s, next photo in %.1f s",
                     db.get_user(con, q.from_user.id)[0], photo, label, time.time() - started)

    elif data == "undo":
        photo = db.undo_last(con, q.from_user.id, BATCH)
        if photo:
            await show_photo(update, photo)

    elif data == "examples":
        await q.message.reply_html("Выбери класс, чтобы посмотреть примеры:", reply_markup=examples_keyboard())

    elif data.startswith("ex|"):
        c = int(data.split("|")[1])
        caption = f"{c} · {CLASSES[c]}\n{EXAMPLE_NOTES[c]}"
        album = [InputMediaPhoto(db.file_id(con, f) or (PHOTOS_DIR / f).read_bytes(),
                                 caption=caption if i == 0 else None)
                 for i, f in enumerate(EXAMPLES[c])]
        msgs = await q.message.reply_media_group(album)
        for f, m in zip(EXAMPLES[c], msgs):
            if not db.file_id(con, f):
                db.save_file_id(con, f, m.photo[-1].file_id)
        await q.message.reply_text("Ещё примеры или продолжить?", reply_markup=examples_keyboard())

    elif data == "reset" and not SHARED:
        db.reset_user(con, q.from_user.id, BATCH)
        await q.edit_message_text("Метки удалены, начинаем с нуля.")
        await show_photo(update, edit=False)

    elif data == "go":
        await show_photo(update, edit=False)


def main():
    global BATCH, SHARED
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=BATCH)
    BATCH = ap.parse_args().batch
    n, shared = con.execute("SELECT COUNT(*), COUNT(need) FROM photos WHERE batch = ?", (BATCH,)).fetchone()
    if not n:
        raise SystemExit(f"No photos in batch {BATCH} (python -m labeling.make_main)")
    SHARED = shared > 0

    token = os.getenv("LABEL_BOT_TOKEN")
    if not token:
        raise SystemExit("Put LABEL_BOT_TOKEN into .env")
    db.add_photos(con, [f for fs in EXAMPLES.values() for f in fs], "examples")
    app = (Application.builder().token(token)
           .connect_timeout(30).read_timeout(30).write_timeout(60)   # slow internet, photo uploads
           .concurrent_updates(True)          # several annotators at once don't wait for each other
           .post_init(start_background)
           .post_stop(on_stop)
           .build())
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CommandHandler("rules", rules))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(ChatMemberHandler(on_added_to_channel, ChatMemberHandler.MY_CHAT_MEMBER))
    app.add_error_handler(on_error)
    logging.info("Labeling bot started, batch %s (%d photos, %s)", BATCH, n,
                 "shared between annotators" if SHARED else "everyone labels everything")
    app.run_polling(bootstrap_retries=-1, allowed_updates=Update.ALL_TYPES)   # keep retrying if telegram is not reachable at start


if __name__ == "__main__":
    main()
