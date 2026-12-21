# GeoLocEST

**Annad aerofoto, saad teada, kus Eestis see tehtud on.** Paari meetri täpsusega, sageli mõne sekundiga.

![Päringupilt leitud kohas kaardi peal](docs/liides.jpg)

Pildil pole vaja koordinaate ega metaandmeid. GeoLocEST võrdleb seda kogu Eesti ortofotoga ja paneb
leitud kohas kaardi peale. Liuguriga saad ise vaadata, kas teed ja majad jooksevad kokku. Kõik töötab
sinu arvutis, ühtegi mudelit pole selle jaoks treenitud.

*In English: GeoLocEST finds where in Estonia an aerial photo was taken by searching the national
orthophoto. It combines DINOv2 retrieval with DISK + LightGlue verification, uses only pretrained models
and open data, and runs locally on one NVIDIA GPU. The web page is available in English.*

[Proovi ise](#proovi-ise) · [Kuidas see töötab](#kuidas-see-töötab) · [Kui hästi see töötab](#kui-hästi-see-töötab) ·
[Kuidas see valmis](#kuidas-see-valmis) · [Piirid](#piirid) · [Loe edasi](#loe-edasi)

## Proovi ise

Vaja on NVIDIA videokaarti, Python 3.12 ja PyTorchi CUDA-ga.

```
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python ehita.py --koht 58.38 26.72 --raadius 15     # Tartu ja 15 km selle ümber
python server.py                                    # http://127.0.0.1:7861
```

`ehita.py` laeb ortofoto ja ehitab sellest otsinguindeksi. Alusta väikesest alast:

| ala                      | allalaadimine                             | kettale                     |
|--------------------------|-------------------------------------------|-----------------------------|
| 15 km ümber valitud koha | ~50 min töövälisel ajal                   | ~1 GB pilte                 |
| kogu Eesti (`--eesti`)   | ~47 h töövälisel ajal, kalendris ~3 päeva | ~55 GB pilte + 11 GB indeks |

Kogu Eesti indeksi arvutamine võtab RTX 3090 peal lisaks umbes 5 tundi ja otsing vajab ~11 GB
videomälu. Katkestatud ehitus jätkub sama käsuga.

> **Miks nii aeglaselt?** Laadimine on meelega piiratud. Ortofoto tuleb Maa- ja Ruumiameti tasuta avalikust
> teenusest, mille [tingimused](https://geoportaal.maaamet.ee/est/teenused/wms-wfs-wcs-teenused/maa-ja-ruumiameti-kaarditeenuste-kasutustingimused-p24.html)
> lubavad massilist allalaadimist ainult töövälisel ajal ja keelavad teisi kasutajaid segada. Seepärast laeb
> skript üle 2000 tile'i suurusi alasid ainult tööpäeviti kell 18–8 ja nädalavahetusel; tööajal käivitades jääb
> see ootama. Lisaks küsib see kuni 25 tile'i sekundis. See piir pole tingimustes kirjas, vaid on meie valitud
> viisakas tempo, mida saab muuta võtmega `--tempo`.

Käsurealt saab otsida ka ilma veebileheta:

```
python search.py pilt.jpg             # põhja suund teadmata
python search.py pilt.jpg --no-rot    # põhi on üleval
```

## Kuidas see töötab

Eesti on suur: kui võrrelda pilti hoolikalt iga kohaga, kuluks ühe vastuse peale umbes 27 päeva.
Seepärast käib otsing kahes etapis. Esimene on kiire ja ligikaudne, teine aeglane ja täpne.

### Ettevalmistus: Eesti 17 miljoniks aknaks

Ortofoto lõigatakse kattuvateks ruutudeks laiusega 125 m kuni 2 km. Närvivõrk **DINOv2** teeb igast ruudust
**tunnusvektori** (*embedding*): arvurea, mis kirjeldab, mis ruudul on ja kuidas see paikneb. Sarnased kohad
saavad sarnased tunnusvektorid. DINOv2 on alusmudel (*foundation model*), mis on õppinud tohutust hulgast
piltidest üldiselt nägema, seega töötab see aerofotodel ka ilma lisatreeninguta. Seda sammu tehakse üks kord.

### 1. etapp: kus näeb umbes selline välja?

Ka sinu pildist tehakse tunnusvektor ja seda võrreldakse kõigi 17 miljoniga. See võtab alla 0,1 sekundi ja alles
jääb 200 kõige sarnasemat kohta.

![200 kandidaati Eesti kaardil](docs/etapp1.jpg)

*Viljandi pildi 200 kandidaati. Otsing pakub tihedalt hoonestatud linnu: Tallinna, Pärnut, Tartut,
Kuressaaret. Roosa ring on õige koht.*

### 2. etapp: kas see on täpselt sama koht?

Igas kandidaadis otsib **DISK** äratuntavaid punkte, näiteks katusenurki ja teeriste, ning **LightGlue**
leiab neile sinu pildil paarilised. Seejärel kontrollib **RANSAC**, kas paarid sobivad kokku ühe nihke, pöörde ja
mõõtkavaga. Vales kohas klapib juhuslikult paar punkti, õiges sageli sadu.

![Ühtivad punktid Viljandi näidispildil](docs/etapp2.jpg)

*Vasakul 2020. aasta pilt, paremal praegune ortofoto. Kokku ühtib 241 punkti, joonisel on osa neist.*

Punktide arv otsustab ka vastuse:

| ühtivaid punkte | vastus                                      |
|-----------------|---------------------------------------------|
| 50 või rohkem   | kindel vaste                                |
| 25–49           | nõrk vaste koos hoiatusega                  |
| alla 25         | kohta ei leitud, näed 10 lähimat kandidaati |

Leitud koht tuleb sageli mõne sekundiga. Kui sobivat kohta pole, võrreldakse läbi kõik 200 ja see võtab umbes
minuti.

Kindlat vastet proovitakse veel kaheksa nihutatud kaardilõiguga. Kui see laguneb, saad hoiatuse. Programm ei
varja kahtlasi vasteid: viimase otsuse teed sina pilti ja kaarti võrreldes.

## Kui hästi see töötab

Proovikiviks oli Tartu Ülikooli geograafia osakonna iganädalane
[Pildimõistatus](https://geograafia.ut.ee/et/sisu/pildimoistatuse-arhiiv): 335 küsimust aastatest 2016–2026,
koos avalike vastustega. Need on hea test, sest pilte valis inimene, kes tahtis, et need oleksid rasked. Paljud on
aastaid vanemad kui ortofoto, millest otsitakse, ja mõni polegi aerofoto, vaid reljeefikaart.

* **Leitud 201 pilti 335-st**, aerofotodest umbes 63%.
* **194 kindlast vastest oli vale üks**, ja selle märgib stabiilsuse kontroll nüüd kahtlaseks.
* **Viimase hooaja pildid** leiti kõik, vanematega läheb raskemaks: metsa raiutakse, maju ehitatakse,
  põllule tekib päikesepark.

50 punkti piir valiti samade piltide järgi, seega uute piltidega võib valesid kindlaid vasteid tulla veidi rohkem.

GeoLocEST sündis huvist, kas sellist otsingut saab teha automaatselt. Pildimõistatuse lahendamiseks see mõeldud ei ole:
mõistatuse mõte on ise otsida. Kui autor on mõistatusele GeoLocESTi leitud vastuse saatnud, on juures
alati olnud kirjas, et selle leidis masin.

## Kuidas see valmis

**1. Esimene versioon (oktoobri algus 2026).** DINOv2, LightGlue ja kaks akende taset. Praegusest ortofotost
lõigatud proovipildid leidis see peaaegu alati. Päris piltidest leidis umbes pooled. Õppetund: sama
ortofotoga testides petad iseennast.

**2. Tunnusvektor, mis teab, kus miski asub.** Algne tunnusvektor ütles hästi, et pildil on järv ja tee, aga kehvasti, et järv
on vasakul. Pildi neli veerandit läksid tunnusvektorisse eraldi ja samast 141 pildist leiti 70 asemel 77. Kogu komplektist
leiti nüüd 158.

**3. Väikesed pildid.** 150 m lai pilt on kahekilomeetrises aknas vaid täpp. Alguses tehti suurte akende
veeranditest eraldi tunnusvektorid ja otsiti põhjasuunaliselt: **187**.

**4. Kõrvalepõige: treenimine.** Proovisime DINOv2 peenhäälestada sama koha eri aastate fotodega. Tulemus oli
191: 20 pilti tuli juurde, 16 kadus. Jätsime mudeli treenimata.

**5. Päris 125 m aknad.** Veerandi asemel sai iga väike ala oma terava pildi ja oma tunnusvektori. Lihtne mõte, 12
miljonit akent ja parim tulemus: **201**.

**6. Üks visa valevaste.** Kadrioru luigetiik „leiti“ Nasvalt 58 punktiga. Kaardilõiku veidi nihutades vaste
kadus, samas kui kõik 193 õiget jäid püsima. Sellest sai stabiilsuse kontroll.

**7. Avalik versioon (detsember 2026).** Uus veebileht tõi välja vana vea: pööratud pildi õige koht leiti
esimesena, aga punkte võrreldi pööramata pildiga. Kuressaare näidis andis enne parandust 5 punkti, pärast 553.

Mis veel ei aidanud: värvide ühtlustamine, mustvalge pilt, tasakaalustatud PCA valim ja lihtsalt rohkem
kandidaate. Numbrid on [tehnilises kirjelduses](docs/TEHNIKA.md#8-katsed-ja-õppetunnid).

## Piirid

* **Alla ~80 m laiad pildid** jäävad enamasti leidmata. Raasiku tuulteroosikujulisest platsist tehtud ~45 m pildi
  puhul oleks kontroll õiges kohas andnud 32 punkti, aga õige aken oli alles 109. kohal ja väikesi aknaid
  kontrollitakse 50.
* **Mets, põld, raba ja vesi:** pole nurki, millest kinni hakata.
* **Suured muutused, lumi ja väga vanad fotod.** Vahel pole ka õiges kohas enam midagi ühist.
* **Umbes 45° viltu pildid.** Pööra need lehel enne sirgemaks.
* **Kaldfotod** töötavad ainult väikese kaldega.
* **Ainult Eesti ja ainult aerofotod.**

## Loe edasi

* [Tehniline kirjeldus](docs/TEHNIKA.md): andmed, vektorid, kontroll, mõõtmised ja failid
* [Seotud teadustööd](docs/KIRJANDUS.md): millele see toetub; lähim eelkäija on AnyLoc
* [Mudelite, andmete ja teenuste tingimused](THIRD_PARTY.md)

Kood on [MIT litsentsiga](LICENSE). Ortofoto ja aadressid: Maa- ja Ruumiamet, avaandmed. Leitud koha aadressi
küsimiseks saadetakse koordinaadid Maa- ja Ruumiameti aadressiteenusele (varuks OpenStreetMapi Nominatim), pilt ise
arvutist ei lahku.
