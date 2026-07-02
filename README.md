# GPT-1M TinyStories

## Setup
```
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

## Run
```
python -m src.prepare_data
python -m src.train
python -m src.generate "Once upon a time"
```

## Config
Edit `config.py` for model size, lr, steps.
