# Note Publisher NR

Publica billetes en Mercado Libre e Instagram.

- `app.py`: servidor. `bgremove.py`: fondo blanco para billetes. `templates/index.html`: pantalla.
- Start Command en Render: `gunicorn app:app --timeout 120`
- Variables en Render: APP_PASSWORD, OPENAI_API_KEY, NUMISTA_API_KEY, IG_ACCESS_TOKEN, ML_CLIENT_ID, ML_CLIENT_SECRET, ML_REDIRECT_URI
