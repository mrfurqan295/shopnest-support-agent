# Product catalog

`products.jsonl` holds 10,266 real products from the
[Best Buy open data set](https://github.com/BestBuyAPIs/open-data-set), which is in the public
domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)). ShopNest is made up and
has nothing to do with Best Buy.

The names, prices and descriptions are from about 2016. The data has no stock, no reviews and no
discounts, and the agent says so when somebody asks.

## What I changed

[`import_best_buy.py`](import_best_buy.py) turns about 51,000 entries into this file:

- keeps 41 departments and leaves out accessories that the source files under the main product,
  such as a laptop sleeve under laptops
- gives every department one of our categories, because the category decides the refund window
- merges the colors of a product into one entry
- leaves out entries that name Best Buy or its services
- keeps the cheapest entry when a name appears twice

`embeddings.npz` holds one vector per product. Calculating them takes about five minutes, so they
are saved here. The file remembers which texts and which model it was made from, and it is ignored
when they no longer match.

## Change the selection

```powershell
python -m data.catalog.import_best_buy products.json.gz   # from the data set linked above
python -m data.seed.catalog --embed                       # new embeddings, then load them
```

The database also gets the 32 products that the fake orders use, so the catalog has 10,298 in all.
