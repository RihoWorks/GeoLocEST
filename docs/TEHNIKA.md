# Tehniline kirjeldus

Kuidas otsing täpselt töötab, mida mõõdeti ja mis ei aidanud. Lühike ülevaade on [README-s](../README.md).

![Kaks etappi: indeks tehakse üks kord, iga päring läbib kiire ja täpse etapi](skeem_etapid.png)

## 2. Andmed: Maa- ja Ruumiameti ortofoto

**Allikas:** Maa- ja Ruumiameti WMTS-teenus, kiht `foto`
(`https://tiles.maaamet.ee/tm/wmts/1.0.0/foto/default/LEST/{z}/{rida}/{veerg}.jpg`), avaandmed
(CC BY 4.0). Kasutame Eesti **L-EST97** ruudustikku (EPSG:3301): see on meetrites ja moonutusvaba,
piksli suurus on igal pool Eestis sama.

| tase | m/px | tile (256 px) | kasutus                                 |
|------|------|---------------|-----------------------------------------|
| 9    | 7.8  | 2 km          | katvuskaart                             |
| 11   | 1.95 | 500 m         | indeks (0,5 / 1 / 2 km aknad), kontroll |
| 12   | 0.98 | 250 m         | indeks (250 / 500 m aknad), kontroll    |
| 13   | 0.49 | 125 m         | indeks (125 m väikesed aknad), kontroll |

Ruudustiku nurk on `x = 40500, y = 7017000` (`geosearch/grid.py`).

**Katvuskaart:** kus ortofotot pole (meri, naaberriigid), tagastab teenus ~670-baidise
asenduspildi. Tasemel 9 laetakse kõik ~25 000 tile'i ja jäetakse alles need, kus on päris pilt;
järgmistel tasemetel laetakse ainult nende „laste“ tile'id. Tulemus: tasemel 11 ~193 000 tile'i
(3 GB), tasemel 12 ~785 000 (~11–13 GB). Allalaadimine on jätkatav ja kõik jääb kettale puhvrisse
(`data/tiles`).

## 3. Indeks: libisevad aknad ja DINOv2

### Aknad

Päringu ulatus pole teada, seega lõigatakse ortofoto **mitmes mõõtkavas** ruutakendeks, mis
kattuvad 50% (samm = pool akent).

![Kattuvad aknad mitmes mõõtkavas](skeem_aknad.png)

| indeks               | tase | aknad                               | aknaid      |
|----------------------|------|-------------------------------------|-------------|
| `data/index_pyr`     | 11   | 500 m, 1 km, 2 km                   | ~986 000    |
| `data/index_l12_pyr` | 12   | 250 m, 500 m                        | ~3,74 milj. |
| `data/index_l13_pyr` | 13   | 125 m (väikesed aknad, oma PCA 256) | ~11,9 milj. |

Aken jäetakse välja, kui üle 30% sellest on tühi või kui pind on ühtlane (avavesi). Töötlus käib
32 × 32 tile'i plokkidena GPU-l; iga ploki vektorid kirjutatakse kohe kettale ja ehitus on
`--resume` abil jätkatav (bitt-täpselt sama tulemus).

**Rusikareegel: iga mõõtkava, mida tahad leida, peab olema indekseeritud.** DINOv2 vektor talub
umbes poolteisekordset mõõtkava erinevust ja kontroll proovib veel ×0,7–1,4 ning ühe taseme
jämedamalt, seega on vaja aknaid iga kahekordse astme kohta. Iga peenem aste on aga neli korda
suurem:

| akna suurus            | aknaid (kogu Eesti) | püramiid PCA 512 |
|------------------------|---------------------|------------------|
| 500 m … 2 km (tase 11) | ~1 milj.            | ~1 GB            |
| 250 m, 500 m (tase 12) | ~3,7 milj.          | ~3,8 GB          |
| 125 m (tase 13)        | ~15 milj.           | ~15 GB           |

Väikesed pildid on suures aknas vaid laik: 150 m ala on 2 km aknas DINOv2 sisendis (224 px) ainult
17 pikslit. Seepärast on tasemel 13 eraldi **125 m väikeste akende indeks** (PCA 256 + whitening,
5,9 GB). Varem kasutati selle asemel taseme 12 akende veerandeid (8×8 tüki keskmine suurest
aknast); päris 125 m aken kui terve mudelisisend oli sama vektorite arvuga selgelt parem: umbes pool
võidust tuli klappivast mõõtkavast ja naabrite konteksti puudumisest, pool taseme 13 detailidest.

![Sama 150 m ala tasemetel 11, 12 ja 13 ning 2 km aknas](mootkava.jpg)

*Sama 150 m ala tasemetel 11, 12 ja 13. Paremal 2 km aken nii, nagu DINOv2 seda näeb (224 px): punane ruut
on kogu päringupilt.*

![Veerand suurest aknast ja päris 125 m aken](tase13.jpg)

*Vasakul taseme 12 250 m aken mudeli sisendina, veerand märgitud. Keskel sama veerand nii, nagu see
vektoris on: 8 × 8 tükki suurest aknast. Paremal taseme 13 125 m aken terve mudelisisendina, 16 × 16 tükki.*

### DINOv2 kirjeldaja (ruumiline püramiid)

Iga aken vähendatakse 224 × 224 pikslini ja lastakse läbi **DINOv2 ViT-B/14**
(`facebook/dinov2-base`): iseõppinud (self-supervised) alusmudel (*foundation model*), mille tunnused kirjeldavad pildi
struktuuri ja paigutust ning töötavad kohatuvastuses ilma lisatreeninguta.

![Ruumiline püramiid: CLS, üldine keskmine ja neli veerandit, PCA-ga 512 arvuks](skeem_pyramiid.png)

*Alumised numbrid on püramiidi kasutuselevõtu ajast, enne väikeste akende indeksit (8. osa).*

```
osad = [CLS, mean(kõik tokenid), mean(vasak-ülemine 8×8), mean(parem-ülemine), mean(vasak-alumine), mean(parem-alumine)]
v = PCA_512_whitening( normalize( concat( normalize(osa) for osa in osad ) ) )   # 6 × 768 = 4608 → 512
```

* **Kuus osa võrdse kaaluga:** `CLS` kannab paigutust ja semantikat, üldine keskmine maakatte
  jaotust, neli veerandit seda, *kus* miski pildil on. Sisemine normeerimine annab igale osale
  kaalu 1/6; välimine viib vektorid samale skaalale, millega PCA treeniti.
* **PCA 512 + whitening** (60 000 juhusliku akna peal, repos kaasas `pca/pyr_pca.npz`; `make_pca.py`
  arvutab selle uuesti juhuslikest tile'idest, valikuliselt k-means tasakaalustusega) hoiab alles ~94% infost
  ja teeb indeksi 4,8 GB suuruseks. Tulemus normeeritakse, nii et skalaarkorrutis on
  koosinussarnasus.
* **Väikesed aknad** (tase 13): sama püramiidi vektor, aga oma PCA 256 + whitening (`make_pca.py
  --levels 13 --pyr-dim 256`). Päringu vektor arvutatakse üks kord ja projitseeritakse kummagi PCA-ga.
* **Salvestus:** `vecs.npy` (N × 512 või 256, float16), `meta.npy` (N × 3: keskpunkt x, y L-EST97-s ja
  akna laius), `pca.npz`.
* **Kiirus:** RTX 3090 peal ~1000 akent/s; tase 11 ~22 min, tase 12 ~70 min, tase 13 ~3 h 15 min
  (taseme 13 tile'id ~37 GB on vajalikud ainult ehitamisel).

## 4. Otsing 1. etapp: vektorotsing

`geosearch/locate.py → Locator.retrieve`

1. **Päring:** pildist lõigatakse keskelt ruut. Valikuliselt 4 pööret (0°, 90°, 180°, 270°)
   Google'i või drooni piltide jaoks; põhjasuunaliste piltide puhul (veebiliideses vaikimisi,
   käsurealt `--no-rot`) pöördeid ei tehta. Kontroll pöörab päringu samamoodi, nagu aken leiti, sest
   punktide sobitaja talub ainult umbes 45° pööret.
2. **Sarnasus:** kõik vektorid on GPU mälus; iga akna skoor on `max(V · q_pööre)`. Üks
   maatrikskorrutis, alla 0,1 s.
3. **Top 1500 → dubleerimise eemaldamine:** kandidaat jäetakse alles ainult siis, kui ükski parem
   kandidaat pole lähemal kui pool akent. Tulemus: **150 erinevat kohta** (`--verify`) ja
   samamoodi **50 väikest akent** (`TOP_QUAD`), vaheldumisi. Suurte ja väikeste akende sarnasused
   pole omavahel võrreldavad (eri PCA), seega on kummalgi oma kandidaatide eelarve.

**Vektorid väljaspool GPU-d:** GPU mälu on mugavusvalik, mitte vajadus (~11 GB koos väikeste akendega,
ilma nendeta ~6 GB). Alternatiivid: RAM / FAISS täisotsing (täpne, ~0,5–1 s), FAISS IVF-PQ
(ligikaudne, ~1 GB) või PostgreSQL + pgvector (`halfvec`, HNSW; 512 mõõdet mahub indeksi piiri
sisse). Indeksi **ehitamiseks** on GPU praktiliselt vajalik.

## 5. Otsing 2. etapp: geomeetriline kontroll

`geosearch/locate.py → Locator.verify`, `geosearch/match.py`

![Kontroll: DISK, LightGlue, RANSAC](skeem_kontroll.png)

1. **Kaardilõik** kandidaadi ümbrusest (2,5 × akna laius). Tase valitakse nii, et aken oleks
   ~700 px lai: 250 m → tase 13, 500 m → 12, 1–2 km → 11.
2. **Mõõtkava ühtlustamine:** päringupildi lühem külg = akna laius kaardi pikslites.
3. **DISK** (Tyszkiewicz jt, NeurIPS 2020): õpitud tunnuspunktid, kuni 2048 pildi kohta.
4. **LightGlue** (Lindenberger jt, ICCV 2023): transformer-põhine sobitaja (teek **kornia**).
5. **RANSAC sarnasusteisendus** (`cv2.estimateAffinePartial2D`): 4 vabadusastet (nihe, pööre,
   mõõtkava). Juhuslikult 2 punktipaari → teisendus → loetakse paarid, mis sobivad ±6 px
   täpsusega; kuni 5000 korda, parim võidab. Vähe vabadusastmeid tähendab, et juhuslikud paarid ei
   saa „kogemata“ sobida.
6. **Skoor** = ühtivate punktide arv: õige koha puhul tavaliselt 50–1000, vale koha puhul
   peaaegu alati alla 20, harva kuni 45.

**Mitmevariandiline kontroll:** päring võib olla teiselt aastalt või aastaajalt. Teravamal
tasemel koonduvad punktid peentesse detailidesse (rohi, rööpad, varjud), mis muutuvad; jämedamal
tasemel jäävad alles püsivad struktuurid. Kui põhivariant annab alla 60 punkti, proovitakse ka ühe
võrra jämedamat taset ja päringu mõõtkava ×0,7 ja ×1,4. Näide: kevadine tiigipilt andis tasemel 13
2–4 ühtivat punkti, tasemel 12 52.

**Tulemuse hinnang** (`locate.match_status`, `locate.weak_note`):

| ühtivaid punkte | tulemus                                                                                                                                                             |
|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ≥ 50            | **vaste**                                                                                                                                                           |
| 25–49           | **nõrk vaste**: näidatakse hoiatusega „vaata kontrollpilt ja kaart üle“ (kui punktide kumer kate on alla 15% pildist, lisaks „punktid koondunud väikesesse alasse“) |
| < 25            | ei leitud                                                                                                                                                           |

Päris päringute testis olid kõik valevasted 25–45 punktiga; 50+ punkti juures ei olnud ühtegi
(lävi on valitud samade andmete põhjal, kõrgeim valevaste oli 45 punkti, seega varu on väike).
Vahemikus 25–49 on umbes iga kolmas vaste õige, seega neid ei peideta, vaid otsuse teeb kasutaja
kontrollpildi järgi. Punktide kate üksi ei eralda valevasteid usaldusväärselt (valevasteid esines
ka 16–38% kattega), seega on see ainult hoiatuses.

**Stabiilsuse kontroll** (`Locator.stability`): 50+ punktiga parim vaste kontrollitakse uuesti kaheksa
nihutatud kaardilõiguga. Kui see püsib vähem kui neljal korral, näidatakse seda nõrgana koos hoiatusega.
Päris päringutes püsisid kõik 193 õiget kindlat vastet vähemalt 4 korral 8-st, ainus valevaste 0–2 korral.
Midagi ei eemaldata: otsustab kasutaja.

**Sama koha ühendamine** (`locate.merge_same_place`): sama koht tuleb sageli mitme kandidaadi kaudu
(aken, väike aken, naaberaken). Lähestikku langevad tulemused ühendatakse, alles jääb parim, ja
`same_place` ütleb, mitu kandidaati selle leidis.

**Varajane peatus:** kui kandidaat saab ≥ 150 punkti, ülejäänuid ei kontrollita (vastus 1–7 s).
Muidu kontrollitakse kõik 200 kandidaati mitmes variandis, umbes 1–2 minutit.

## 6. Väljund: koordinaadid, aadress, aruanne

* **Asukoht:** päringupildi keskpunkt viiakse RANSAC-i teisendusega kaardi pikslitesse ja sealt
  L-EST97 meetritesse; WGS84-ks teisendab **pyproj**. Viga on tavaliselt paar meetrit. Teisendusest
  saab ka pildi mõõtkava (tegelik ulatus meetrites) ja pöörde põhja suhtes, ehk sisuliselt
  automaatse georefereeringu.
* **Aadress** (`search.place_info`): Eestis Maa- ja Ruumiameti **In-ADS** aadressiteenus
  (L-EST97 koordinaadid otse: `x` = ida, `y` = põhi): ametlik aadress, asustusüksus (EHAK) ja
  katastriüksuse tunnus. Väljaspool Eestit või vea korral on varuks OpenStreetMapi **Nominatim**
  (kuni 1 päring sekundis). Teenustele läheb ainult leitud koordinaat.
* **Usaldus** (käsurea aruandes): kõrge / hea / madal ühtivate punktide arvu, järgmise *teise* koha
  punktide suhte ja kokkulangevate kandidaatide arvu järgi.
* **Käsurea väljund** kaustas `results/`: kontrollpilt (päring ja ortofoto kõrvuti, ühtivad punktid
  joontena, päringu jalajälg punase raamina) ja tekstiaruanne (koordinaadid, aadress, usaldus,
  ulatus, pööre, lingid, kandidaatide tabel). Kui vastet ei leita, on tabelis kümme enim punkte
  saanud kandidaati käsitsi ülevaatamiseks.
* **Veebiliides** (`server.py` ja `web/`, ainult `127.0.0.1`): pildi lohistamine või kleepimine (Ctrl+V),
  kärpimine ja pööramine, päringupilt leitud kohas kaardi peal koos läbipaistvuse liuguriga, kandidaadid
  pisipiltidena, indekseeritud ala kiht, lingid X-GIS 2, Google Mapsi ja OpenStreetMapi. Päringupilte kettale ei salvestata.

## 7. Täpsus

**Sünteetiline test** (`evaluate.py`): juhuslik koht üle Eesti, laius 200 m – 2 km, lõigatud
teiselt tasemelt kui indeks, värvi- ja JPEG-moonutustega; vale = viga üle 100 m.

| indeks           | õigeid (40 päringut) | alla 500 m  | 500 m+      |
|------------------|----------------------|-------------|-------------|
| tase 11          | 80%                  | 6 / 14      | 26 / 26     |
| **tase 11 + 12** | **98%**              | **13 / 14** | **26 / 26** |

Õigetel vastetel oli viga 0–4 m. Sünteetiline test on aga liiga lihtne, sest päring on samalt
ortofotolt kui indeks (vt 8. osa, whitening'u lõks).

**Vanemad ortofotod** (`evaluate_old.py`): 25 kohta 18 linnast, päringud Maa- ja Ruumiameti
ajaloolise WMS-i kihtidest (`kaart.maaamet.ee/wms/ajalooline`, kevadlennud):

| päringu allikas           | õigeid  | ühtivate punktide mediaan |
|---------------------------|---------|---------------------------|
| praegune ortofoto         | 23 / 23 | 511                       |
| 2020 asulad (~5 a vanem)  | 14 / 15 | 237                       |
| 2015 asulad (~10 a vanem) | 9 / 12  | 193                       |

Kõik vead tekkisid vektorotsingus: õige koht ei jõudnud kandidaatide hulka. Kontroll ei eksinud
kordagi.

**Päris päringud** (335 inimese valitud ja kärbitud ortofoto väljalõiget aastatest 2016–2026;
andmeid ei avaldata; põhjasuunaline otsing, 150 akent + 50 väikest akent, üks täielik jooks): aerofotodest
leiti ~63%, kindla vastega (50+ punkti) ~60%; **194 kindlast vastest oli 1 vale** (väikese punktikattega
juhusvaste). Stabiilsuse kontroll (5. osa) näitab selle nüüd hoiatusega. Ettevaatust: 50 punkti lävi valiti samade andmete põhjal (see ei ole puutumata testvalim).
Veerandite asemel taseme 13 väikesed aknad tõstsid õigete arvu umbes 7%. Viimase hooaja pildid, mis on tehtud indeksiga samalt ortofotolt, leiti kõik;
vanemate puhul langeb leidmine maastiku muutuse tõttu.

**Oraakli test:** leidmata piltide õige koht (vastusest teada) kontrolliti otse: ~31% annab õigel
kohal kindla vaste (viga vektorotsingus), ~59% ei anna ka õigel kohal vastet (maastik muutunud,
liiga väike, struktuurita). Täiusliku vektorotsinguga oleks ülempiir ~65%. Õige koht oli
vektorotsingus mediaanselt ~3200. kohal 4,7 miljonist: parima 0,1% seas, aga mitte esimeste 150 seas.

## 8. Katsed ja õppetunnid

Tulemused mõõdeti eraldi valimitel (testkohtade ümbrus PCA arvutamisest välja jäetud). Katsete kood
sõltub avaldamata päringutest ja pole siin repos.

* **PCA:** 1536 → 512 mõõdet ei kaotanud praktiliselt midagi (512 komponenti seletab 96%), indeks
  3× väiksem.
* **Whitening'u lõks:** sünteetilises testis tõusis õige koht esimeseks 77% → 94%, teise aasta
  fotodel võitu polnud. Sama ortofoto päringud erinevad ainult „üldise ilme“ komponentide poolest,
  mida whitening summutab. **Vektorotsingu parandusi tuleb hinnata teise aasta / aastaaja
  päringutega.**
* **CLS ja keskmise kaal:** 0,5 / 0,5 on optimumi lähedal; ainult keskmine kaotab paigutuse.
* **Ruumiline püramiid:** CLS + 1×1 + 2×2, PCA 512 + whitening tõstis vanade
  fotode puhul õige koha esimesele kohale 9 → 14 korral 27-st ja leidmist 70 → 77 (141 päringut).
  2×2 talub nihet paremini kui 3×3.
* **PCA lekkimine:** PCA arvutamine testkohtade ümbrust sisaldaval valimil paisutas tulemust
  (18/23/26 → pärast parandust 14/22/24).
* **Veerandid:** täiendusena tõstsid
  60–150 m piltide leidmist 26 → 34 (alla 100 m: 6 → 11). Veerandid on aga tundlikumad ja toovad
  ka nõrku valevasteid; tehisaken PCA järel ei tööta (whitening ei ole lineaarne).
* **Teravam ei ole alati parem:** teise aastaaja päringu puhul andis tase 13 2–4 punkti, tase 12
  52 (vt mitmevariandiline kontroll).
* **Seaded:** põhjasuunaline otsing (ilma pööreteta) ja 50 veerandit 30 asemel tõstsid raskete
  piltide leidmist 16 → 29 (161 pildist); taseme 13 125 m aknad veerandite asemel lisasid veel ~14. Tasakaalustatud PCA (k-means) andis praegusega sama tulemuse.
* **Kandidaatide arv:** rohkem kandidaate aitab vähe (õige koht on mediaanselt ~3200. kohal) ja
  toob nõrku valevasteid juurde.
* **Värvi normaliseerimine** (valge tasakaal, CLAHE, mustvalge päring): ei aidanud; mustvalge
  kahjustas. Raskete päringute probleem on sisu muutus, mitte värv.
* **Kaldaerofotod:** väikese kaldega foto tugevate struktuuridega (ristmik,
  staadion) leiti ilma muudatusteta; homograafiaga venitamine andis vähem punkte.

## 9. Piirangud

* **Väga väikesed pildid.** Praktiline piir on umbes 80 m, sest väikseim otsinguaken on 125 m. Näide:
  ~45 m pilt tuulteroosikujulisest platsist Raasikul jäi leidmata, kuigi samal kohal ühtis 32 punkti. Õige
  aken oli vektorotsingus 109. kohal, väikesi aknaid kontrollitakse aga 50.
* **Ühtlane maastik:** mets, raba, põld, vesi.
* **Suured ajalised muutused:** ehitus, raied, päikesepargid. Indeks on tehtud ühelt (praeguselt)
  ortofotolt.
* **Talvised ja väga vanad fotod:** lumi, mustvalge ja aastakümnete muutused ei anna ka õigel
  kohal ühtivaid punkte.
* **Ainult Eesti** ja **ainult ortofoto:** reljeefikaarte ja vanu kaarte ei leita.
* **Viltu pildid:** kui põhja suund on teadmata, proovitakse nelja suunda. Umbes 45° viltu pilt jääb kahe
  suuna vahele; pööra see lehel enne sirgemaks.
* **Kaldvaated:** sarnasusteisendus eeldab otse ülevalt vaadet; väike kalle töötab.

## 10. Edasiarendus

* **Vektorotsingu peenhäälestus** (suurim võimalik võit): kontrastiivne õpe sama koha eri aastate
  ortofotodel (Maa- ja Ruumiameti ajaloolised kihid on koordinaatidega seotud, märgendeid pole
  vaja) ja rasked negatiivsed näited süsteemi enda kontrollist. Hinnang ilma petmiseta:
  geograafiliselt eraldatud test (nt 3–4 maakonda treeningust välja).
  LoRA-piloot (4000 kohta, viimased 6 plokki) leidis päris päringutest kokku ainult 4 pilti rohkem ja
  kaotas osa varem leitutest, seega kasutusse see ei läinud. Lubavam on treening, mis hoiab vektorid
  algse mudeli lähedal (destilleerimine).
* **Reljeefi indeks:** varjutatud pinnamudel ei muutu ajas, tasastel aladel on struktuuri vähe.
* **Kaldaerofotod:** kerge kalle homograafiaga, keskmine RoMa / cross-view mudelitega, tugev
  3D ja pinnamudeliga.
* **Väiksem rakendus:** 25% akende ülekate ja väikeste akende ärajätmine → ~2 GB indeks, 8 GB GPU.
* **Muud kasutused:** vanade aerofotode georefereerimine (automaatsed kontrollpunktid, GeoTIFF),
  drooni asukoht ilma GPS-ita (kohalik indeks, pardaarvuti), vaatamisväärsuste tuvastus maapinna
  fotodelt.

## 11. Failid

```
geosearch/
  grid.py                  L-EST97 ruudustik, tile'id, koordinaatide teisendus
  tiles.py                 tile'ide allalaadimine, kettapuhver, mosaiigi koostamine
  embed.py                 DINOv2 kirjeldaja: püramiid + PCA (512 / 256)
  match.py                 DISK + LightGlue + RANSAC
  locate.py                otsingu tuum: Locator, load_index, load_quads, dedupe, merge_same_place,
                           coverage, match_status
  device.py                seadme valik (cuda / mps / cpu)
download.py                andmete allalaadimine (katvuskaart -> tile'id)
make_pca.py                PCA juhuslike akende peal (--balance K: k-means tasakaalustatud valim)
build_index.py             indeksi ehitus (--pca, --quad-pca, --resume)
search.py                  käsurea otsing, aruanne, aadress (In-ADS / Nominatim)
server.py, web/            veebiliides (FastAPI + Leaflet): kärpimine, päringupilt kaardi peal, eesti/inglise
ehita.py                  tile'id + indeksid ühe käsuga, piiratud tempoga (25 tile'i/s), jätkatav
pca/                      valmis PCA failid (püramiid 512; tase 13 256)
evaluate.py                sünteetiline test
evaluate_old.py            test vanemate (2015/2020) ortofotodega
tests/test_core.py         kiired testid ilma GPU ja andmeteta: koordinaadid, kandidaadid, allalaadimise ootamine
tests/test_server.py       veebiserveri API, otsingujärjekord, otsitava ala piir (vajab teeki httpx)
tests/test_ehita.py        ehita.py ala, tile'ide hinnang, võõra indeksi kaitse
tests/test_web.py          web/app.js: kas punkt on otsitava ala sees (vajab Node.js-i)
data/                      tile'id ja indeksid (suur, mitte versioonihaldusse)
```
