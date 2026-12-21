FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY evaluation/test_questions ./evaluation/test_questions

# Inside the container the web chat must listen beyond the container itself; compose
# publishes it on the host's 127.0.0.1 only.
ENV WEB_HOST=0.0.0.0
ENTRYPOINT ["ai-act"]
CMD ["web"]
