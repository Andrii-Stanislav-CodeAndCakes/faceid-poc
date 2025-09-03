FROM node:20-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci

FROM deps AS builder
WORKDIR /app
COPY tsconfig.json ./
COPY src ./src
COPY migrations ./migrations
RUN npm run build

FROM node:20-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
# optional: for healthcheck scripts etc.
RUN apk add --no-cache curl
COPY --from=builder /app/dist ./dist
COPY --from=deps /app/node_modules ./node_modules
COPY migrations ./migrations
CMD ["node", "dist/main.js"]