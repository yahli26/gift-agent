FROM python:3.11-slim

WORKDIR /workspaces/gift-agent

# Install system dependencies for PostgreSQL client
RUN apt-get update && apt-get install -y \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt* ./
RUN if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi

COPY . .

CMD ["sleep", "infinity"]