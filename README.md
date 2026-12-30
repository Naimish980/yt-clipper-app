# YT Clipper - Auto Captioned Shorts

YouTube link do, duration chuno, aur app khud speech sun kar captions bana kar 9:16 (Shorts) clips deta hai.

## Kya-kya chahiye

1. **Python 3.10+**
2. **ffmpeg** (libass ke saath, jo default builds mein hota hai)
   - Windows: `winget install ffmpeg`
   - Mac: `brew install ffmpeg`
   - Ubuntu/Debian: `sudo apt install ffmpeg`

## Setup (ek baar)

```bash
cd yt-clipper-app
python -m venv venv
# Windows:  venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Chalana

```bash
python app.py
```

Browser mein kholo: **http://localhost:5000**

Pehli baar Whisper model (≈500 MB for `small`) download hoga, isliye thoda time lagega.

## Settings

| Setting | Kaam |
|---|---|
| Clip duration | Har clip kitne sec ki ho (10 - 90) |
| Kitne clips | Video mein kitne clips banane hain |
| Skip | Video ke shuru ke kitne sec chhod ne hain (intro) |
| Caption bhasha | Auto, Hindi ya English. Hinglish ke liye Auto best hai |
| Font / size / colour | Caption ka look |
| Background box | Koi nahi, black, yellow ya red box |
| Outline | Text ke chaaron taraf stroke |
| Position | Top, middle, bottom |
| UPPERCASE | Captions capital letters mein |

## Accuracy badhani ho to

Whisper model badalne ke liye environment variable set karo:

- `WHISPER_MODEL=base` : fast, kam accurate
- `WHISPER_MODEL=small` : default, balanced
- `WHISPER_MODEL=medium` : Hindi / Hinglish ke liye behtar, lekin slow aur zyada RAM
- `WHISPER_MODEL=large-v3` : sabse accurate, GPU recommended

Windows PowerShell: `$env:WHISPER_MODEL="medium"; python app.py`
Mac/Linux: `WHISPER_MODEL=medium python app.py`

## Devanagari (Hindi) captions

Font field mein aisa font naam daalo jo computer par installed ho, jaise `Noto Sans Devanagari` ya `Nirmala UI` (Windows par already hota hai). Font install nahi hoga to captions default font mein dikhenge.

## Common problems

- **"Video download nahi ho paya"**: `pip install -U yt-dlp` karo. YouTube aksar yt-dlp update maangta hai.
- **"ffmpeg error"**: ffmpeg terminal mein chal raha hai ya nahi, check karo (`ffmpeg -version`). Captions ke liye libass wala build chahiye.
- **Captions galat ya khaali**: Video mein clear speech nahi hai, ya bhasha galat detect hui. Caption bhasha manually chuno, ya `WHISPER_MODEL=medium` try karo.
- **Bahut slow**: Lambi video (20+ min) mein transcription minutes le sakta hai. Chhota model use karo ya chhoti video try karo.

## Files

```
yt-clipper-app/
├── app.py              Flask backend (download, transcribe, cut, burn captions)
├── requirements.txt
├── README.md
├── static/
│   └── index.html      Frontend (settings, preview, progress, results)
└── outputs/            Bane hue clips yahan save hote hain (job ke hisaab se folder)
```

## Important

Sirf woh videos use karo jinke aap owner ho ya jinke use ki permission hai. Copyright content ke liye YouTube ki terms bhi check karna.
