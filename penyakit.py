"""Basis pengetahuan penyakit daun tomat. Dicocokkan ke nama kelas dataset lewat kata kunci."""

def _p(id, nama, ilmiah, penyebab, tingkat, kata_kunci, gejala, penanganan, pencegahan):
    return dict(id=id, nama=nama, ilmiah=ilmiah, penyebab=penyebab, tingkat=tingkat,
                kata_kunci=kata_kunci, gejala=gejala, penanganan=penanganan, pencegahan=pencegahan)

DAFTAR = [
    _p("bacterial_spot", "Bercak Bakteri", "Xanthomonas spp.", "Bakteri", "sedang", ["bacterialspot", "bacteria"],
       ["Bercak kecil gelap dan tampak basah", "Sering dikelilingi halo kuning", "Daun menguning lalu gugur"],
       ["Buang daun terinfeksi", "Semprot bakterisida berbahan tembaga sesuai label", "Jangan bekerja saat tanaman basah"],
       ["Gunakan benih sehat", "Rotasi tanaman", "Sterilkan alat"]),
    _p("early_blight", "Bercak Kering (Early Blight)", "Alternaria solani", "Jamur", "sedang", ["earlyblight"],
       ["Bercak cokelat dengan cincin konsentris", "Dimulai dari daun tua bagian bawah", "Jaringan di sekitar bercak menguning"],
       ["Pangkas daun bawah yang sakit", "Gunakan fungisida (mis. klorotalonil atau mankozeb) sesuai label"],
       ["Pasang mulsa", "Rotasi 2-3 tahun", "Pemupukan seimbang"]),
    _p("late_blight", "Busuk Daun (Late Blight)", "Phytophthora infestans", "Oomycete", "tinggi", ["lateblight"],
       ["Bercak besar hijau kelabu seperti tersiram air panas", "Lapisan putih di bawah daun saat lembap", "Menyebar sangat cepat"],
       ["Segera cabut dan musnahkan tanaman yang parah", "Semprot fungisida khusus oomycete sesuai label"],
       ["Atur jarak tanam", "Hindari penyiraman dari atas", "Pakai varietas tahan"]),
    _p("leaf_mold", "Kapang Daun (Leaf Mold)", "Passalora fulva", "Jamur", "sedang", ["leafmold", "leafmould", "mold"],
       ["Bercak kuning pucat di permukaan atas", "Kapang zaitun-cokelat di bawah daun"],
       ["Kurangi kelembapan dan perbaiki sirkulasi udara", "Buang daun sakit", "Fungisida sesuai label bila perlu"],
       ["Ventilasi rumah tanam", "Jangan menanam terlalu rapat"]),
    _p("septoria", "Bercak Septoria", "Septoria lycopersici", "Jamur", "sedang", ["septoria"],
       ["Banyak bercak bulat kecil", "Tengah abu-abu dengan tepi gelap", "Titik hitam di tengah bercak"],
       ["Buang daun bergejala", "Fungisida berbahan tembaga atau klorotalonil sesuai label"],
       ["Bersihkan sisa tanaman", "Mulsa", "Rotasi tanaman"]),
    _p("spider_mite", "Tungau Laba-laba", "Tetranychus urticae", "Hama (tungau)", "sedang", ["spidermite", "mite"],
       ["Bintik kuning halus", "Jaring tipis di bawah daun", "Daun kering kecokelatan"],
       ["Semprot air ke bawah daun", "Gunakan minyak hortikultura, sabun insektisida, atau akarisida"],
       ["Periksa daun rutin", "Jaga musuh alami"]),
    _p("target_spot", "Bercak Sasaran (Target Spot)", "Corynespora cassiicola", "Jamur", "sedang", ["targetspot"],
       ["Bercak cokelat berpola cincin seperti sasaran", "Dapat menyerang daun dan buah"],
       ["Buang daun sakit", "Fungisida sesuai label"], ["Perbaiki sirkulasi udara", "Rotasi tanaman"]),
    _p("mosaic_virus", "Virus Mosaik", "Tomato mosaic virus (ToMV)", "Virus", "tinggi", ["mosaic"],
       ["Pola belang hijau muda dan tua", "Daun keriting atau menyempit", "Pertumbuhan terhambat"],
       ["Tidak ada obat; cabut dan musnahkan tanaman sakit", "Cuci tangan dan sterilkan alat"],
       ["Benih bebas virus", "Varietas tahan", "Jangan merokok dekat tanaman"]),
    _p("yellow_curl", "Virus Kuning Keriting", "Tomato yellow leaf curl virus (TYLCV)", "Virus (vektor kutu kebul)", "tinggi",
       ["yellowleafcurl", "leafcurl", "curlvirus", "yellowvirus", "tylcv"],
       ["Daun menggulung ke atas", "Tepi daun menguning", "Tanaman kerdil, bunga rontok"],
       ["Cabut tanaman terinfeksi", "Kendalikan kutu kebul (perangkap kuning, insektisida sesuai label)"],
       ["Jaring pelindung bibit", "Varietas tahan", "Bersihkan gulma inang"]),
    _p("leaf_miner", "Pengorok Daun", "Liriomyza spp.", "Hama (serangga)", "sedang", ["leafminer", "miner"],
       ["Alur putih berkelok pada daun", "Daun mengering bila serangan berat"],
       ["Petik daun yang terserang", "Pasang perangkap kuning"], ["Periksa bibit sebelum tanam", "Jaga musuh alami"]),
    _p("powdery_mildew", "Embun Tepung", "Leveillula taurica", "Jamur", "sedang", ["powderymildew", "mildew"],
       ["Lapisan putih seperti tepung", "Bercak kuning di daun"],
       ["Buang daun berat", "Sulfur atau fungisida sesuai label"], ["Sirkulasi udara baik"]),
    _p("healthy", "Daun Sehat", "Solanum lycopersicum", "Tidak ada", "sehat", ["healthy", "sehat", "normal"],
       ["Warna hijau merata", "Tidak ada bercak atau deformasi"],
       ["Tidak perlu tindakan khusus"], ["Siram teratur di pangkal tanaman", "Pantau daun tiap minggu"]),
]

def cari(nama_kelas):
    kunci = "".join(c for c in nama_kelas.lower() if c.isalnum())
    for d in DAFTAR:
        if any(k in kunci for k in d["kata_kunci"]):
            return {k: v for k, v in d.items() if k != "kata_kunci"}
    return dict(id="lain", nama=nama_kelas.replace("_", " "), ilmiah="", penyebab="Belum terdata", tingkat="sedang",
                gejala=[], penanganan=["Konsultasikan dengan penyuluh pertanian."], pencegahan=[])

# Ringkasan dan kondisi pemicu untuk halaman detail
DETAIL = {
    "bacterial_spot": ("Infeksi bakteri yang menimbulkan bercak kecil gelap pada daun, batang, dan buah.",
                       "Cuaca hangat, hujan atau percikan air, serta benih dan alat yang terkontaminasi."),
    "early_blight": ("Penyakit jamur yang umum, dikenali dari bercak cokelat berlingkar seperti papan target.",
                     "Suhu hangat, daun sering basah, dan tanaman yang kekurangan hara."),
    "late_blight": ("Penyakit sangat merusak yang dapat menghabiskan pertanaman dalam waktu singkat.",
                    "Udara sejuk dan lembap, hujan atau kabut berkepanjangan."),
    "leaf_mold": ("Jamur yang banyak menyerang tomat di rumah tanam dengan sirkulasi udara buruk.",
                  "Kelembapan tinggi (di atas 85%) dan tajuk yang terlalu rapat."),
    "septoria": ("Jamur yang menghasilkan banyak bercak kecil, biasanya mulai dari daun bawah.",
                 "Percikan air hujan, cuaca hangat lembap, dan sisa tanaman sakit di tanah."),
    "spider_mite": ("Tungau sangat kecil yang mengisap cairan sel daun dari permukaan bawah.",
                    "Cuaca panas dan kering, tanaman berdebu atau kurang air."),
    "target_spot": ("Jamur yang menimbulkan bercak berpola sasaran pada daun dan buah.",
                    "Suhu hangat dan daun basah dalam waktu lama."),
    "mosaic_virus": ("Virus yang membuat warna daun belang dan menurunkan hasil panen.",
                     "Menular lewat sentuhan, alat, benih, dan sisa tanaman terinfeksi."),
    "yellow_curl": ("Virus yang membuat daun menggulung dan tanaman kerdil.",
                    "Populasi kutu kebul (Bemisia tabaci) yang tinggi."),
    "healthy": ("Daun tanpa gejala penyakit atau serangan hama yang terlihat.",
                "Dipertahankan dengan penyiraman teratur, hara seimbang, dan pemantauan rutin."),
}
