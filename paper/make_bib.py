import urllib.request, time, json, re
H="Ahmet Hakan Gökşenli"; A="Ali Enes Gök"
refs=[ # key, doi, analyst (None = background, cited only)
("zhang2026dose","10.1088/2058-9565/ae7b80",H),("zhao2025quap","10.1088/2058-9565/addf74",H),
("guo2025hybrid","10.1016/j.neunet.2025.107776",H),("zhao2026qsuap","10.1002/qute.202500791",H),
("chu2023qtrojan","10.1109/ICASSP49357.2023.10096293",H),("chu2023qdoor","10.1109/QCE57702.2023.00124",H),
("pan2026qmifgsm","10.1007/s42484-026-00409-1",H),("huang2024qfcnn","10.1007/s11128-024-04310-3",H),
("zhang2026qpurgan","10.1016/j.physa.2026.131907",H),("ghosh2025primer","10.1109/JPROC.2025.3630989",H),
("chen2024nisq","10.1109/MCAS.2024.3349665",H),("afane2026dqas","10.1007/s42484-026-00353-0",H),
("bai2025survey","10.1109/TCSS.2024.3482723",H),("ruzbahani2026qaeas","10.1016/j.jisa.2026.104495",H),
("wang2019nc","10.1109/SP.2019.00031",H),
("peng2024adaptive","10.1109/TIFS.2024.3349869",A),("gao2022stripvita","10.1109/TDSC.2021.3055844",A),
("li2025taskdriven","10.1109/TIFS.2025.3620985",A),("gao2019strip","10.1145/3359789.3359790",A),
("tan2020bypassing","10.1109/EuroSP48549.2020.00019",A),("jiang2026sbda","10.1109/TDSC.2026.3681562",A),
("liu2024trojdef","10.1109/TNNLS.2022.3204283",A),("wei2024bdmmt","10.1109/TIFS.2024.3376968",A),
("zhang2026benchmark","10.1007/s11433-025-2943-6",A),("shi2026qchnn","10.1016/j.future.2026.108542",A),
("elmaouaki2025metrics","10.1002/qute.202400601",A),("qiao2026certssbd","10.1109/TIFS.2026.3667460",A),
("wu2025backdoorbench","10.1007/s11263-025-02447-x",A),("li2024survey","10.1109/TNNLS.2022.3182979",A),
("liu2018finepruning","10.1007/978-3-030-00470-5_13",A),
("biamonte2017qml","10.1038/nature23474",None),("havlicek2019feature","10.1038/s41586-019-0980-2",None),
("kandala2019mitigation","10.1038/s41586-019-1040-7",None),("cerezo2021vqa","10.1038/s42254-021-00348-9",None),
("schuld2021encoding","10.1103/PhysRevA.103.032430",None),("liu2020vulnerability","10.1103/PhysRevA.101.062331",None),
("ren2022experimental","10.1038/s43588-022-00351-9",None),("west2023towards","10.1038/s42256-023-00661-1",None),
("nielsen2010qcqi","10.1017/CBO9780511976667",None),("schuld2021book","10.1007/978-3-030-83098-4",None),
("giurgica2020zne","10.1109/QCE49297.2020.00045",None),
]
out=[]; log=[]
for key,doi,who in refs:
    req=urllib.request.Request("https://api.crossref.org/works/"+doi+"/transform/application/x-bibtex",
        headers={"User-Agent":"BLG472E-coursework-bib/1.0"})
    try:
        b=urllib.request.urlopen(req,timeout=30).read().decode("utf8").strip()
        b=re.sub(r"^@(\w+)\{[^,]*,","@\1{"+key+",",b,count=1)
        if who: b=b.rstrip("}").rstrip()+",\n\tnote = {Analyzed by "+who+"}\n}"
        out.append(b); t=re.search(r"title=\{(.*?)\}",b); log.append(f"OK  {key}: {t.group(1)[:90] if t else '?'}")
    except Exception as e:
        log.append(f"ERR {key} {doi}: {e}")
    time.sleep(1.2)
open("refs.bib","w",encoding="utf8").write("\n\n".join(out)+"\n")
print("\n".join(log))
