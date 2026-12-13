CREATE EXTENSION IF NOT EXISTS vector;

-- Facts about the shop itself, such as the date its data was seeded.
CREATE TABLE IF NOT EXISTS store_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    id      integer PRIMARY KEY,
    name    text NOT NULL,
    email   text NOT NULL UNIQUE,
    phone   text NOT NULL,
    address text NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    id         integer PRIMARY KEY,
    name       text NOT NULL UNIQUE,
    category   text NOT NULL,
    price      numeric(10, 2) NOT NULL CHECK (price > 0),
    final_sale boolean NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id           integer PRIMARY KEY,
    customer_id  integer NOT NULL REFERENCES customers (id),
    status       text NOT NULL
                 CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled', 'refunded')),
    placed_on    date NOT NULL,
    shipping_fee numeric(10, 2) NOT NULL CHECK (shipping_fee >= 0),
    total_paid   numeric(10, 2) NOT NULL CHECK (total_paid >= 0),
    note         text
);
CREATE INDEX IF NOT EXISTS orders_by_customer ON orders (customer_id, placed_on DESC);

CREATE TABLE IF NOT EXISTS order_items (
    order_id   integer NOT NULL REFERENCES orders (id) ON DELETE CASCADE,
    product_id integer NOT NULL REFERENCES products (id),
    quantity   integer NOT NULL CHECK (quantity > 0),
    unit_price numeric(10, 2) NOT NULL CHECK (unit_price >= 0),
    PRIMARY KEY (order_id, product_id)
);

CREATE TABLE IF NOT EXISTS shipments (
    id              integer PRIMARY KEY,
    order_id        integer NOT NULL UNIQUE REFERENCES orders (id) ON DELETE CASCADE,
    carrier         text NOT NULL,
    tracking_number text NOT NULL,
    shipped_on      date NOT NULL,
    expected_on     date NOT NULL,
    delivered_on    date
);

CREATE TABLE IF NOT EXISTS tracking_events (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    shipment_id integer NOT NULL REFERENCES shipments (id) ON DELETE CASCADE,
    happened_at timestamptz NOT NULL,
    location    text NOT NULL,
    description text NOT NULL
);
CREATE INDEX IF NOT EXISTS tracking_by_shipment ON tracking_events (shipment_id, happened_at);

CREATE TABLE IF NOT EXISTS refunds (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- UNIQUE is the last line of defence for "one refund per order".
    order_id   integer NOT NULL UNIQUE REFERENCES orders (id) ON DELETE CASCADE,
    amount     numeric(10, 2) NOT NULL CHECK (amount > 0),
    reason     text NOT NULL,
    created_on date NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id integer NOT NULL REFERENCES customers (id) ON DELETE CASCADE,
    order_id    integer REFERENCES orders (id) ON DELETE CASCADE,
    reason      text NOT NULL,
    summary     text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Changes the customer still has to confirm.
CREATE TABLE IF NOT EXISTS pending_actions (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    customer_id integer NOT NULL REFERENCES customers (id) ON DELETE CASCADE,
    kind        text NOT NULL CHECK (kind IN ('refund', 'ticket')),
    payload     jsonb NOT NULL,
    status      text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'confirmed', 'cancelled')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    expires_at  timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS help_chunks (
    id            integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    doc           text NOT NULL,
    section_title text NOT NULL,
    category      text NOT NULL,
    url           text NOT NULL,
    position      integer NOT NULL,
    text          text NOT NULL,
    embedding     vector(384) NOT NULL,
    -- A match in the section title (A) counts more than one in the text (B).
    search_text   tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', section_title), 'A')
        || setweight(to_tsvector('english', text), 'B')
    ) STORED,
    UNIQUE (doc, position)
);
CREATE INDEX IF NOT EXISTS help_chunks_by_words ON help_chunks USING gin (search_text);

-- What the store sells, for product questions. The orders use the products table, so this
-- one can be rebuilt at any time.
CREATE TABLE IF NOT EXISTS catalog (
    id          integer PRIMARY KEY,
    name        text NOT NULL,
    brand       text,
    department  text NOT NULL,
    category    text NOT NULL,
    price       numeric(10, 2) NOT NULL CHECK (price > 0),
    description text NOT NULL,
    final_sale  boolean NOT NULL,
    embedding   vector(384) NOT NULL,
    -- The department goes in with and without its s: to Postgres, TV and TVs are two words.
    search_text tsvector GENERATED ALWAYS AS (
        setweight(
            to_tsvector('english', name || ' ' || department || ' ' || rtrim(department, 's')), 'A'
        )
        || setweight(to_tsvector('english', description), 'B')
    ) STORED
);
CREATE INDEX IF NOT EXISTS catalog_by_words ON catalog USING gin (search_text);
CREATE INDEX IF NOT EXISTS catalog_by_price ON catalog (department, price);

CREATE TABLE IF NOT EXISTS answer_cache (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    question   text NOT NULL UNIQUE,
    embedding  vector(384) NOT NULL,
    answer     text NOT NULL,
    citations  jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Only used with USAGE_IN_DATABASE=true. Loading new shop data leaves it alone.
CREATE TABLE IF NOT EXISTS usage_log (
    id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    timestamp         timestamptz NOT NULL,
    feature           text NOT NULL,
    model             text NOT NULL,
    prompt_tokens     integer NOT NULL,
    completion_tokens integer NOT NULL,
    latency_ms        integer NOT NULL,
    cost_usd          double precision NOT NULL,
    estimated         boolean NOT NULL
);
