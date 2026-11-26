# WiredHealth Mental Health Support Bot

A Python prototype for recording users’ text check-ins, calculating sentiment scores, and generating supportive replies through Telegram. The project also contains a Flask API for chat integrations and separate scripts for training emotion and survey classifiers.

## Features

- Telegram bot with signup, login, logout, user listing, and account deletion commands.
- VADER sentiment scoring for user messages, with sentiment-based reply templates.
- Local CSV storage for user profiles and daily sentiment history.
- Optional emotion prediction from a trained bidirectional LSTM when debug mode is enabled.
- Flask endpoints for Dialogflow-style chat webhooks and Telegram/Discord account linking, backed by Firestore.
- Separate training scripts for text emotion classification and survey-based overwhelm classification.
- A standalone NLTK pattern-matching chatbot example.

## System Architecture

1. **Telegram bot (`main.py`):** Telegram messages are scored with VADER, added to per-user CSV history, and answered with a supportive template. `/debug` also returns the text sentiment, daily score, and LSTM emotion prediction.
2. **Integration API (`flaskAPI.py`):** Flask accepts chat text from a Dialogflow-style webhook or Telegram/Discord endpoints, scores it with VADER, and stores text and scores in Firestore. Other routes link, search, disconnect, or look up messaging accounts.
3. **Model training:** `LSTM_Emotion_Classifier.py` trains a BiLSTM from labeled text and saves its model files. `CNN_Mental_Health_Profiler.py` trains a dense neural network from survey and sentiment features to predict an overwhelm category.
4. **Standalone demo (`chatbot.py`):** Runs a separate NLTK rule-based chatbot; it is not connected to the Telegram bot.

## Tech Stack

- Python
- `python-telegram-bot` using the legacy `Updater` / `Filters` API
- Flask
- Firebase Admin SDK and Firestore
- TensorFlow / Keras
- NLTK and VADER Sentiment
- Pandas, NumPy, scikit-learn, TextBlob, and Matplotlib
- CSV, JSON, HDF5, and Pickle model/data files

## Project Structure

```text
.
├── main.py
├── flaskAPI.py
├── LSTM_Emotion_Classifier.py
├── CNN_Mental_Health_Profiler.py
├── chatbot.py
├── Constants.py
├── Data.csv
├── Data_Folder/
│   └── CompounScoreData*.csv
├── network.json
├── network.h5
└── labelEncoder.pickle
```

`CNN_Mental_Health_Profiler.py` is named as a CNN, but its model is a feed-forward dense network.

## Setup and Run

### Dependencies

No `requirements.txt` or lockfile is included. The code imports Flask, `python-telegram-bot`, `firebase-admin`, TensorFlow/Keras, NLTK, VADER Sentiment, Pandas, NumPy, scikit-learn, TextBlob, and Matplotlib. `main.py` downloads the NLTK WordNet and stopwords corpora at startup. Its Telegram imports use the pre-v20 API, so a current `python-telegram-bot` release may require code changes.

### Telegram bot

`main.py` expects these files under `PFD2/`: `Data.csv`, `Data_Folder/CompounScoreData<ID>.csv`, `network.json`, `network.h5`, `tokenizer.pickle`, and `labelEncoder.pickle`. The current folder instead has `Data.csv`, `Data_Folder/`, and some model files at the project root; `PFD2/` and `tokenizer.pickle` are absent. Adjust the code paths or prepare the expected directory and model assets before starting the bot.

The bot token is hard-coded in `main.py`. Once the token and required files are configured, start the bot with:

```bash
python main.py
```

### Flask API

`flaskAPI.py` expects the Firebase Admin service-account JSON file `wiredhealth-b104-firebase-adminsdk-sfm9e-3e450423b4.json` in the project root, and a Firestore project configured for that account. The credential file is not included. After supplying it, start the development server with:

```bash
python flaskAPI.py
```

The built-in Flask server is for local development. Put authentication and a production WSGI server in place before exposing the API.

### Model training scripts

- `LSTM_Emotion_Classifier.py` expects `PFD2/train.txt` and `PFD2/test.txt`, with text and emotion labels separated by semicolons. It writes the model JSON, weights, tokenizer, and label encoder under `PFD2/`.
- `CNN_Mental_Health_Profiler.py` expects a survey CSV at `PFD2/WiredHealth.csv`. Its `update()` helper downloads a CSV from a configured Google Sheet, but the call is currently commented out. The script trains immediately when run.
- `chatbot.py` can be launched independently with `python chatbot.py`.

## Flask API Routes

| Route | Purpose |
|---|---|
| `GET /` | Health check |
| `POST /telegram` | Accepts JSON with `teleId` and `text`, then records sentiment in Firestore |
| `POST /chat` | Accepts a Dialogflow-style body with `queryResult.queryText` and `session` |
| `GET /discord/<discid>/<text>` | Records a Discord user's text and sentiment |
| `GET /tconnect/<serverId>/<teleId>` / `GET /dconnect/<serverId>/<discId>` | Link a messaging account to a user |
| `GET /tsearch/<teleId>` / `GET /dsearch/<discId>` | Check whether a messaging account is linked |
| `GET /tdisconnect/<teleId>` / `GET /ddisconnect/<discId>` | Remove a messaging-account link |
| `GET /tname/<teleId>` | Look up a user's name by Telegram ID |

## Configuration and Safety

- There is no `.env` loading or environment-variable configuration in the current code. Telegram tokens are hard-coded in `main.py` and `Constants.py`; rotate those credentials and move them to a secret store before sharing or deployment. `Constants.py` is not imported by the other Python files.
- `flaskAPI.py` loads a Firebase service-account file from a hard-coded path. Keep that credential file out of version control.
- The `/delete` command uses a hard-coded admin password, and the Flask routes do not implement authentication in this code. Replace the password and restrict API access before deployment.
- The sentiment and emotion outputs are experimental text-analysis signals. This project is not a diagnostic tool or a substitute for professional mental-health care.

## Current Snapshot Notes

The checked-in layout does not match several paths expected by the scripts, and required runtime assets are missing, including `PFD2/tokenizer.pickle`, the LSTM training text files, and the Firebase service-account credential. The bot and API therefore need configuration and path fixes before they can run from this folder.
