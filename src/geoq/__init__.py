"""geoq — harness per lo studio "Geometry before quantizers".

Moduli:
  config      percorsi e registry (modelli, dataset, griglia)
  data        preparazione e caricamento dei dataset in formato unificato
  embed       calcolo e cache degli embedding (locale e API)
  search      ricerca esatta e merge dei top-k
  quantizers  metodi di compressione con interfaccia comune
  metrics     recall rispetto al float32, nDCG, due stadi
  geometry    statistiche della geometria (anisotropia, spettro, margini)
  predictor   legge rumore/margine: calibrazione di κ e recall simulata
  run         runner della griglia, riprendibile
  collect     unisce i risultati in un'unica tabella
"""
__version__ = "0.1.0"
