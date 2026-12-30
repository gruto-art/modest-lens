# ModestLens

Real-time video filter for AR glasses (target: Meta Quest 3 / 3S). It continues sleeves in the wearer's own fabric, adds a headscarf, or removes a person from the scene. Prototype: works on video on a Mac, not yet tried on a headset.

![hijab](docs/hijab.gif)
![vanish](docs/vanish.gif)

Left: camera. Right: output. Stock footage by [Mixkit](https://mixkit.co).

<div dir="rtl">

## מה זה עושה

מסנן וידאו בזמן אמת למשקפי מציאות רבודה. שלושה מצבים, ואפשר לשלב ביניהם:

- `--look sleeves` – ממשיך את הבגד הקיים לשרוולים ארוכים, באותו צבע ובאותו בד.
- `--look hijab` – שרוולים, ועוד מטפחת שמכסה שיער, אוזניים וצוואר.
- `--vanish X,Y` – מעלים את מי שעומד בנקודה הזאת (0 עד 1). אפשר כמה פעמים. במצב מצלמה לוחצים על האדם עם העכבר.

## התקנה והרצה

</div>

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python tools/get_models.sh

.venv/bin/python src/run.py cam --look hijab                                  # webcam, q quits
.venv/bin/python src/run.py in.mp4 -o out.mp4 --look none --vanish .75,.6     # needs ffmpeg
.venv/bin/python src/server.py --look hijab                                   # headset bridge
.venv/bin/python tests/test_gate.py && .venv/bin/python tests/test_vanish.py
```

<div dir="rtl">

## איך זה עובד

1. YOLO11n-seg מוצא אנשים, ו-YuNet עם genderage מעריכים מין וגיל לאורך כמה פריימים.
2. MediaPipe מפריד עור, בגד, שיער ופנים, ומוצא מפרקים ו-478 נקודות פנים.
3. **שרוולים** (`garment.py`): צבע ודוגמת בד נלקחים מהבגד עצמו, והאור מהיד.
4. **מטפחת** (`scarf.py`): מפת גובה תלת-ממדית שנצמדת לקו הפנים, עם תאורה לפי הפנים.
5. **העלמה** (`vanish.py`): זוכר את הרקע האמיתי שהמצלמה כבר ראתה ומזיז אותו יחד איתה. רק מה שלא נראה אף פעם מושלם ב-MI-GAN, ברקע, בלי לעכב את התמונה.

## מהירות

חציון על MacBook M1 עמוס, 720p. אלה לא מספרים של משקפיים.

| מצב | זמן לפריים |
|---|---|
| שרוולים | 33ms |
| מטפחת ושרוולים | 78ms |
| העלמת אדם | 79ms |
| מטפחת והעלמה יחד | 117ms |

## כלל הגיל

לא מלבישים את מי שאולי מתחת ל-18. צריך לפחות 5 קריאות פנים, חציון גיל 25 ומעלה, ואחוזון 20 של 21 ומעלה. בספק לא נוגעים, ולכן גם מבוגרות רבות יישארו ללא שינוי. האומדן אינו מדויק.

## Quest 3

`quest/` מכיל לקוח Unity שמתחבר ל-Unity-PassthroughCameraApiSamples. **הוא עוד לא קומפל ולא נוסה על משקפיים.** העיבוד רץ על המחשב, בחיבור USB: `adb reverse tcp:8799 tcp:8799`. תמונות לא נשמרות.

## מגבלות

- מאחורי מי שנעלם ולא נראה אף פעם, הרקע מומצא ונראה מטושטש. חפץ שהוא מחזיק עלול להישאר באוויר.
- מטפחת דורשת פנים גלויות. אין חצאית.
- סיווג המין טועה לפעמים. שמירת בטיחות: מי שנעלם מהתצוגה עדיין נמצא שם. לא להשתמש בהליכה, בנהיגה או ליד כביש.

## רישיונות

הקוד: AGPL-3.0. המודלים לא נכללים כאן ומורדים מהמקור, לכל אחד רישיון משלו:

</div>

| Model | Licence |
|---|---|
| YOLO11n-seg | AGPL-3.0 |
| MediaPipe models | Apache-2.0 |
| YuNet | MIT |
| InsightFace genderage | non-commercial research only |
| MI-GAN weights | not covered by the repo's MIT licence, StyleGAN2-derived, treat as non-commercial |
