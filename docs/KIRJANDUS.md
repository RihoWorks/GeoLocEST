# Seotud teadustööd

Kirjandusotsing tehtud 2026-10-08. Autorid, ilmumiskoht ja aasta on kontrollitud
arXiv-i, CVF Open Accessi või kirjastuse kirje järgi.

## Kuidas see töö valdkonda paigutub

Lahendus ei ole teaduslikult uus meetod. See paneb kokku kolm hästi uuritud suunda:
**visuaalne kohatuvastus** (1. etapp), **otsing + geomeetriline järelkontroll** (2. etapp) ja
**õhusõiduki asukoha määramine satelliidi- või ortofoto järgi** (ülesande püstitus). Kõige
lähem eelkäija on **AnyLoc**, mis näitas, et DINOv2 tunnused töötavad kohatuvastuseks ilma
treenimiseta ka aerofotodel. Meie töö omapära:

* **kogu riigi ammendav indeks** riikliku ortofoto põhjal (4,7 milj. akent mitmes mõõtkavas,
  üks tavaline GPU);
* **mitte ühtegi treenitud komponenti**, ainult valmismudelid ja avaandmed;
* **hindamine riiklike vanade ortofotodega** (2015, 2020), mis mõõdab aasta ja aastaaja mõju ning
  eristab, kas viga tekib otsingus või kontrollis;
* **hindamine päris päringutega**: inimeste valitud ja kärbitud ortofoto väljalõiked.

## 1. Visuaalne kohatuvastus (Visual Place Recognition, VPR)

| töö | miks oluline |
|-----|--------------|
| Schubert, Neubert, Garg, Milford, Fischer. *Visual Place Recognition: A Tutorial.* IEEE Robotics & Automation Magazine 31(3), 2024. [arXiv:2303.03281](https://arxiv.org/abs/2303.03281) | Hea sissejuhatus: ülesande püstitus, tüüpiline torustik, hindamismeetodid. |
| Arandjelović, Gronat, Torii, Pajdla, Sivic. *NetVLAD: CNN architecture for weakly supervised place recognition.* CVPR 2016. [arXiv:1511.07247](https://arxiv.org/abs/1511.07247) | Valdkonna põhiteos: õpitud globaalne kirjeldaja kohtade otsimiseks. |
| Hausler, Garg, Xu, Milford, Fischer. *Patch-NetVLAD: Multi-Scale Fusion of Locally-Global Descriptors for Place Recognition.* CVPR 2021. [arXiv:2103.01486](https://arxiv.org/abs/2103.01486) | Globaalne otsing + lokaalsete tunnustega ümberjärjestamine mitmes mõõtkavas, sarnane meie kaheetapilisele lähenemisele. |
| Keetha, Mishra, Karhade, Jatavallabhula, Scherer, Krishna, Garg. *AnyLoc: Towards Universal Visual Place Recognition.* IEEE RA-L 9(2), 2024. [arXiv:2308.00688](https://arxiv.org/abs/2308.00688), [projekt](https://anyloc.github.io/) | **Kõige lähem eelkäija.** DINOv2 tunnused ilma lisatreeninguta töötavad eri keskkondades, sh aerofotodel. |
| Izquierdo, Civera. *Optimal Transport Aggregation for Visual Place Recognition* (SALAD). CVPR 2024. [arXiv:2311.15937](https://arxiv.org/abs/2311.15937) | DINOv2 peenhäälestatud kohatuvastuseks. Võimalik asendus meie CLS + keskmise kirjeldajale. |

## 2. Otsing + geomeetriline järelkontroll

| töö | miks oluline |
|-----|--------------|
| Philbin, Chum, Isard, Sivic, Zisserman. *Object retrieval with large vocabularies and fast spatial matching.* CVPR 2007. [doi:10.1109/CVPR.2007.383172](https://doi.org/10.1109/CVPR.2007.383172) | Tõi pildiotsingusse RANSAC-põhise **ruumilise kontrolli** tulemuste ümberjärjestamiseks. Meie 2. etapi idee algallikas. |
| Fischler, Bolles. *Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography.* Communications of the ACM 24(6), 1981. | RANSAC, mis loendab ühtivad punktid (inliers). |

## 3. Õhusõiduki asukoht satelliidi- või ortofoto järgi

| töö | miks oluline |
|-----|--------------|
| Goforth, Lucey. *GPS-Denied UAV Localization using Pre-existing Satellite Imagery.* ICRA 2019, lk 2974–2980. [CMU kirje](https://www.ri.cmu.edu/publications/gps-denied-uav-localization-using-pre-existing-satellite-imagery/) | Drooni allavaatav kaamera vs satelliidipilt. Käsitleb aastaaja ja vaatenurga erinevusi, keskmine viga alla 8 m. |
| He, Cisneros, Keetha, Patrikar, Ye, Higgins, Hu, Kapoor, Scherer. *FoundLoc: Vision-based Onboard Aerial Localization in the Wild.* arXiv 2023 (eeltrükk). [arXiv:2310.16299](https://arxiv.org/abs/2310.16299) | Alusmudelil põhinev kohatuvastus + inertsiaalnavigatsioon satelliidipildi järgi, ilma teadaoleva algasukohata. Keskmine viga alla 20 m. |
| Xu jt. *UAV-VisLoc: A Large-scale Dataset for UAV Visual Localization.* arXiv 2024. [arXiv:2405.11936](https://arxiv.org/abs/2405.11936) | Andmestik: 6742 droonipilti ja 11 satelliidikaarti (Hiina) koos koordinaatidega. Sobiks meie meetodi võrdlemiseks. |

## 4. Cross-view geolokatsioon (kaldvaade / maapealne vaade ↔ satelliit)

| töö | miks oluline |
|-----|--------------|
| Zheng, Wei, Yang. *University-1652: A Multi-view Multi-source Benchmark for Drone-based Geo-localization.* ACM Multimedia 2020, lk 1395–1403. [arXiv:2002.12186](https://arxiv.org/abs/2002.12186) | Drooni, satelliidi ja maapealsed vaated 1652 hoonest. Põhiline võrdlusandmestik drooni kaldvaadete jaoks. |
| Zhu, Yin, Yang, Wu, Yang, Hu. *SUES-200: A Multi-height Multi-scene Cross-view Image Benchmark Across Drone and Satellite.* IEEE TCSVT 33(9), 2023. [arXiv:2204.10704](https://arxiv.org/abs/2204.10704) | Droonipildid neljalt kõrguselt (150–300 m) + satelliit. Mõõdab kõrguse mõju. |
| Deuser, Habel, Oswald. *Sample4Geo: Hard Negative Sampling For Cross-View Geo-Localisation.* ICCV 2023. [arXiv:2303.11851](https://arxiv.org/abs/2303.11851) | Lihtne kontrastiivne treening, mis annab kaldvaatele ja pealtvaatele sama vektori. Võimalik lähtekoht kaldfotode jaoks. |

## 5. Sobitajad suurte vaatenurga muutuste jaoks

| töö | miks oluline |
|-----|--------------|
| Edstedt, Sun, Bökman, Wadenbäck, Felsberg. *RoMa: Robust Dense Feature Matching.* CVPR 2024. [arXiv:2305.15404](https://arxiv.org/abs/2305.15404), [kood](https://github.com/Parskatt/RoMa) | Tihe sobitaja külmutatud DINOv2 tunnuste peal. Väga vastupidav vaatenurga ja välimuse muutustele (varasem arXiv-i pealkiri: *Revisiting Robust Losses for Dense Feature Matching*). |
| Leroy, Cabon, Revaud. *Grounding Image Matching in 3D with MASt3R.* ECCV 2024. [arXiv:2406.09756](https://arxiv.org/abs/2406.09756) | Sobitamine 3D-rekonstruktsiooni abil. Väga suured vaatenurga erinevused. Kood on CC BY-NC-SA, ehk mitteäriliseks kasutuseks. |

## 6. Ülemaailmne fotode geolokatsioon (võrdluseks)

Need tööd lahendavad teistsugust ülesannet: tavalise foto asukoht kogu maailmas, täpsusega
mandrist linnani. Meie ülesanne on kitsam (Eesti), aga meetri täpsusega.

| töö | miks oluline |
|-----|--------------|
| Weyand, Kostrikov, Philbin. *PlaNet – Photo Geolocation with Convolutional Neural Networks.* ECCV 2016. [arXiv:1602.05314](https://arxiv.org/abs/1602.05314) | Geolokatsioon kui klassifitseerimine geograafilistesse rakkudesse. |
| Vivanco Cepeda, Nayak, Shah. *GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization.* NeurIPS 2023. [arXiv:2309.16020](https://arxiv.org/abs/2309.16020) | Pilt ↔ GPS-koordinaat kontrastiivse õppega, pidev asukohakodeering. |
| Haas, Skreta, Alberti, Finn. *PIGEON: Predicting Image Geolocations.* CVPR 2024. [arXiv:2307.05845](https://arxiv.org/abs/2307.05845) | GeoGuessri andmetel treenitud. Üle 40% pakkumistest on 25 km piires, mänguritest top 0,01%. |

## 7. Selles projektis kasutatud mudelid

| töö | kasutus |
|-----|---------|
| Oquab, Darcet jt. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) | Globaalne kirjeldaja (1. etapp). |
| Tyszkiewicz, Fua, Trulls. *DISK: Learning local features with policy gradient.* NeurIPS 2020. [arXiv:2006.13566](https://arxiv.org/abs/2006.13566) | Lokaalsed tunnuspunktid (2. etapp). |
| Lindenberger, Sarlin, Pollefeys. *LightGlue: Local Feature Matching at Light Speed.* ICCV 2023. [arXiv:2306.13643](https://arxiv.org/abs/2306.13643) | Tunnuspunktide sobitamine (2. etapp). |
