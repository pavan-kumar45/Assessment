FROM node:20-bullseye-slim AS builder

WORKDIR /app

# Install system deps required to build 'canvas' and other native modules
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    build-essential \
    libcairo2-dev \
    libpango1.0-dev \
    libjpeg-dev \
    libgif-dev \
    librsvg2-dev \
 && rm -rf /var/lib/apt/lists/*

# Copy package files for caching
COPY package.json package-lock.json* ./

# Install dependencies (including dev deps for build)
RUN npm ci

# Copy source code
COPY . .

# Build the application
RUN npm run build

# Runtime image (smaller)
FROM node:20-bullseye-slim
WORKDIR /app

# Install runtime system deps (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libcairo2 \
    libpango-1.0-0 \
    libjpeg62-turbo \
    libgif7 \
    librsvg2-2 \
 && rm -rf /var/lib/apt/lists/*

# Copy built app from builder stage
COPY --from=builder /app /app

EXPOSE 3000

# Start the application
CMD ["npm", "start"]
