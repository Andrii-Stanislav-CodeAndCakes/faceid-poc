FROM node:20-alpine AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci

FROM deps AS builder
WORKDIR /app
COPY next.config.js tsconfig.json ./
COPY app ./app
COPY components ./components
RUN npm run build

FROM node:20-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
COPY --from=builder /app/.next ./.next
COPY --from=deps /app/node_modules ./node_modules
COPY next.config.js ./
COPY app ./app
COPY components ./components
COPY package.json ./
EXPOSE 3000
CMD ["npm", "start"]