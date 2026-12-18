# Tehran Metro Bottlenecks: a graph + GNN analysis

Which Tehran metro stations hold the network together, what happens if
they close, and what does a graph neural network learn about stations
when nobody tells it their roles?

This is a small, self-contained project. The network analysis
(centrality, closure simulation) is the main part; a two-layer GCN
written from scratch in PyTorch provides station embeddings, which I
cluster and compare against the stations' real roles (transfer,
terminus, regular).

## Data

Station data comes from
[mostafa-kheibary/tehran-metro-data](https://github.com/mostafa-kheibary/tehran-metro-data)
(`data/stations.json`, copied into `data/` here). Each of the 150
stations has English and Persian names, its lines, geographic
coordinates, amenity flags, and a `relations` list of directly
connected neighbours, which is what defines the graph edges.

The resulting network: **150 stations, 162 direct links, 7 lines**,
fully connected, with 18 transfer stations and 14 termini. The
average shortest trip is **12.1 stops** and the longest shortest trip
(the diameter) is **32 stops**.

## Bottlenecks

![Network map](figures/network_bottlenecks.png)

Betweenness centrality — how often a station lies on shortest paths
between other stations — is heavily concentrated in the city centre:

| Station | Lines | Betweenness |
|---|---|---|
| Teatr-e Shahr (تئاتر شهر) | 3–4 | 0.443 |
| Towhid (توحید) | 4–7 | 0.318 |
| Meydan-e Enghelab-e Eslami (میدان انقلاب اسلامی) | 4 | 0.292 |
| Shademan (شادمان) | 2–4 | 0.277 |
| Mahdiyeh (مهدیه) | 3–7 | 0.273 |
| Meydan-e Mohammadiyeh (میدان محمدیه) | 1–7 | 0.255 |
| Meydan-e Hazrat Vali Asr (میدان حضرت ولیعصر) | 3–6 | 0.250 |
| Shahid Beheshti (شهید بهشتی) | 1–3 | 0.246 |

![Bottleneck ranking](figures/bottleneck_ranking.png)

Teatr-e Shahr alone sits on about 44% of all shortest paths. Most of
the top stations are transfer stations, but not all: Meydan-e
Enghelab-e Eslami and Moniriyeh rank high purely because of where they
sit on their line.

## What if a bottleneck station closes?

![Removal impact](figures/removal_impact.png)

Closing one station at a time gives two different kinds of damage:

- **Longer trips, network intact.** Closing Teatr-e Shahr keeps all
  149 remaining stations connected but stretches the average trip by
  **7.1%**. Shademan is worse on this measure: **+12.0%** average path
  length, again without disconnecting anyone.
- **Stations cut off.** Closing Shahid Beheshti splits the network
  into 3 components and strands **20 stations** outside the main
  component — the largest single-station cut. Meydan-e Mohammadiyeh
  strands 14 and Mahdiyeh 7. (Their average path length *drops*,
  because the cut-off branches no longer count.)

Closing the top bottlenecks together escalates quickly: with the top
6 closed, only 84.7% of the remaining stations are still in one
component; with the top 8, that falls to **39.4%** (56 of 142
stations). The centre of the network is doing a lot of structural
work.

## What the GNN learns

The GCN (two layers, 16-dimensional embeddings, trained
self-supervised to reconstruct held-out links from coordinates, line
membership, degree and amenity features) predicts held-out links with
**AUC 0.962** on 24 held-out links — unsurprising on a graph this
small and regular, but it means the embeddings do capture the
structure.

Clustering the embeddings into 7 groups (silhouette 0.349) does
**not** recover station roles: agreement with the
transfer/terminus/regular labels is essentially chance
(adjusted Rand index ≈ 0.005). What the clusters actually follow is
geography and line identity — one cluster is almost purely the
western Line 5 branch towards Karaj, another is the southern
Line 1/3/7 area, and so on. In other words, on this graph the
embeddings learn *where* a station is, not *what kind* of station it
is. Role information is simply not what link reconstruction rewards,
and 18 transfer stations among 150 is a weak signal to begin with.

![Embedding clusters](figures/embedding_clusters.png)

## Run it

```bash
pip install -r requirements.txt
python src/main.py
```

This regenerates the figures in `figures/`, the tables in `results/`
and `results.json`. Everything runs on CPU in well under a minute.

## Layout

- `src/data.py` — load stations, build the graph
- `src/analysis.py` — centrality and closure simulation
- `src/gnn.py` — the from-scratch GCN and embedding training
- `src/main.py` — full pipeline and figures
- `data/stations.json` — station data (see source above)
- `results/` — centrality and removal tables as CSV

## Limitations

- The graph has 150 nodes; the GNN part is an embedding/clustering
  exercise, not a predictive model anyone should deploy.
- Edges are unweighted: no travel times, frequencies, or passenger
  volumes, so "damage" here is purely topological.
- The station data is a community dataset and may lag behind newly
  opened stations or line extensions.

## خلاصه فارسی

در این پروژه شبکه متروی تهران به صورت گراف مدل شده است: ۱۵۰ ایستگاه و
۱۶۲ اتصال مستقیم. با مرکزیت بینابینی، گلوگاه‌های شبکه مشخص شدند؛
تئاتر شهر با حدود ۴۴ درصد از کوتاه‌ترین مسیرها مهم‌ترین ایستگاه است.
بستن شهید بهشتی ۲۰ ایستگاه را از شبکه اصلی جدا می‌کند و بستن هم‌زمان
هشت گلوگاه اصلی، اتصال شبکه را به کمتر از ۴۰ درصد می‌رساند. در بخش
دوم، یک GCN کوچک از صفر پیاده‌سازی شد تا تعبیه ایستگاه‌ها را یاد
بگیرد؛ خوشه‌بندی این تعبیه‌ها بیشتر جغرافیا و خط‌های مترو را نشان
می‌دهد تا نقش ایستگاه‌ها (تقاطعی، پایانه یا معمولی).
