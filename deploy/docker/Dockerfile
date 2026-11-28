# NOT TESTED. M0 visual scaffold only; processing engine uses NumPy.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir .
EXPOSE 8765
CMD ["python", "-m", "xrf_mosaic"]
