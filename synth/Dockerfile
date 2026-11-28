FROM php:8.3-cli
RUN apt-get update && apt-get install -y --no-install-recommends libfreetype6-dev libpng-dev \
 && docker-php-ext-configure gd --with-freetype && docker-php-ext-install gd \
 && rm -rf /var/lib/apt/lists/*
