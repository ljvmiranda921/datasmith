# Website

```bash
python -m http.server --directory docs 8000
# open http://localhost:8000/
```

To rebuild the data:

```bash
PYTHONPATH=. python docs/build_site_data.py
```
