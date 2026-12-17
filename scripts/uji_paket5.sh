#!/bin/bash
# Uji paket contoh KISI 5 (profil versi 2 dan state tertanam Level 3) di engine Bihaba.
#   bash scripts/uji_paket5.sh ~/paket_contoh_5 [OUT_DIR]
# Setiap langkah dicetak; kegagalan satu langkah tidak menghentikan langkah berikutnya.
P="${1:?folder paket_contoh_5}"; O="${2:-/tmp/uji_paket5}"; B="$(dirname "$0")/../build/bihaba-kisi"
M="$P/models/mini_profil2_mlx4.kisi4"; S="$P/models/mini_profil2_mlx4_profil_saja.kisi4"
mkdir -p "$O"
mf() { python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$P/emas/state_$1/MANIFEST.json" "$2"; }
langkah() { echo; echo "━━ $*"; }

langkah "2. Profil v2 tanpa config.json (_profil_saja) dan berkas utama"
"$B" "$S" --dump-logits "$P/emas/mini_profil2_mlx4/ids.i32" "$O/profil_saja.f32"
python3 -I "$P/cek_logit.py" "$P/emas/mini_profil2_mlx4" "$O/profil_saja.f32" --profil setengah
"$B" "$M" --dump-logits "$P/emas/mini_profil2_mlx4/ids.i32" "$O/utama.f32" >/dev/null
cmp -s "$O/profil_saja.f32" "$O/utama.f32" && echo "berkas utama = _profil_saja: identik bit" || echo "berkas utama ≠ _profil_saja"

langkah "3. S03 persona_b (kelas 3, harus LULUS)"
"$B" "$M" --state-tf persona_b - "$O/z_b.f32"
python3 -I "$P/cek_state.py" cek "$M" persona_b "$O/z_b.f32"

langkah "4. S03 persona_a (cek diubah: harus GAGAL, engine menghitung ulang dari ids)"
"$B" "$M" --state-tf persona_a - "$O/z_a.f32"
python3 -I "$P/cek_state.py" cek "$M" persona_a "$O/z_a.f32"
echo "   jalur hitung ulang vs cek benar (harus LULUS):"
python3 -I "$P/cek_state.py" cek "$M" persona_a "$O/z_a.f32" --cek-acuan "$P/emas/state_persona_a"
echo "   jalur state dipakai (BIHABA_STATE_PAKSA=1) vs cek benar (harus LULUS):"
BIHABA_STATE_PAKSA=1 "$B" "$M" --state-tf persona_a - "$O/z_a_paksa.f32"
python3 -I "$P/cek_state.py" cek "$M" persona_a "$O/z_a_paksa.f32" --cek-acuan "$P/emas/state_persona_a"

for p in persona_b persona_a; do
  E="$P/emas/state_$p"; T=$(mf $p t); U=$(mf $p n_user); X=""; [ $p = persona_a ] && X="BIHABA_STATE_PAKSA=1"
  langkah "5. Teacher forcing $p dari state ${X:+($X)}"
  env $X "$B" "$M" --state-tf $p "$E/ids.i32" "$O/tf_$p.f32"
  python3 -I "$P/cek_state.py" tf "$E" "$O/tf_$p.f32"
  langkah "6. Greedy bebas $p: state + giliran user ($U token, satu prefill) + 64 token ${X:+($X)}"
  env $X "$B" "$M" --state-gen $p "$E/ids.i32" $U 64 "$O/gen_$p.i32"
  python3 -I "$P/cek_state.py" bebas "$E" "$O/gen_$p.i32"
  langkah "7. Patokan (a) dan (e) $p, state engine sendiri (t $T, giliran user $U)"
  "$B" "$M" --state-banding "$E/ids.i32" $T $U "$O/a_$p.f32" "$O/a0_$p.f32" "$O/e_$p.f32"
  echo "   (a) state vs tanpa snapshot, kelas 1:"; python3 -I "$P/cek_state.py" banding "$O/a_$p.f32" "$O/a0_$p.f32" --kelas 1
  echo "   (e) state + giliran user vs satu prefill, kelas 1:"; python3 -I "$P/cek_state.py" banding "$O/a_$p.f32" "$O/e_$p.f32" --kelas 1
  echo "   (e) kelas 2:"; python3 -I "$P/cek_state.py" banding "$O/a_$p.f32" "$O/e_$p.f32" --kelas 2
done
echo; echo "Keluaran di $O"
