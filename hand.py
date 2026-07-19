import cv2
import mediapipe as mp
import numpy as np

def main():
    # Inisialisasi MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        min_detection_confidence=0.7, 
        min_tracking_confidence=0.7,
        max_num_hands=2 # Deteksi maksimal 2 tangan
    )

    # Buka kamera
    cap = cv2.VideoCapture(0)
    
    print("=== MULTI-ZONE & INTER-HAND VFX AKTIF ===")
    print("Rentangkan satu tangan untuk efek jaring.")
    print("Dekatkan kedua tangan untuk melihat efek tersambung.")
    print("Tekan 'q' untuk keluar.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Balik frame agar seperti cermin
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Proses deteksi tangan
        results = hands.process(rgb_frame)
        
        # Inisialisasi masker untuk satu tangan (intra-hand)
        mask1 = np.zeros((h, w), dtype=np.uint8) # Jempol - Telunjuk
        mask2 = np.zeros((h, w), dtype=np.uint8) # Telunjuk - Tengah
        mask3 = np.zeros((h, w), dtype=np.uint8) # Tengah - Manis
        mask4 = np.zeros((h, w), dtype=np.uint8) # Manis - Kelingking
        mask5 = np.zeros((h, w), dtype=np.uint8) # Telapak Tangan

        # Inisialisasi masker untuk antar dua tangan (inter-hand)
        mask_inter1 = np.zeros((h, w), dtype=np.uint8) # Antar Jempol
        mask_inter2 = np.zeros((h, w), dtype=np.uint8) # Antar Telunjuk
        mask_inter3 = np.zeros((h, w), dtype=np.uint8) # Antar Tengah
        mask_inter4 = np.zeros((h, w), dtype=np.uint8) # Antar Manis
        mask_inter5 = np.zeros((h, w), dtype=np.uint8) # Antar Kelingking
        
        hulls = []
        all_hand_landmarks = []

        # 1. Proses untuk setiap tangan yang terdeteksi (efek jaring pada satu tangan)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                all_hand_landmarks.append(hand_landmarks) # Simpan landmark untuk proses inter-hand
                lm = hand_landmarks.landmark
                
                # Fungsi pembantu untuk mengambil koordinat piksel
                def get_pt(idx):
                    return (int(lm[idx].x * w), int(lm[idx].y * h))
                
                # Area 1: Celah Jempol (4,2) - Telunjuk (8,5)
                pts1 = np.array([get_pt(4), get_pt(8), get_pt(5), get_pt(2)])
                hull1 = cv2.convexHull(pts1)
                cv2.fillPoly(mask1, [hull1], 255)
                hulls.append(hull1)
                
                # Area 2: Celah Telunjuk (8,5) - Tengah (12,9)
                pts2 = np.array([get_pt(8), get_pt(12), get_pt(9), get_pt(5)])
                hull2 = cv2.convexHull(pts2)
                cv2.fillPoly(mask2, [hull2], 255)
                hulls.append(hull2)
                
                # Area 3: Celah Tengah (12,9) - Manis (16,13)
                pts3 = np.array([get_pt(12), get_pt(16), get_pt(13), get_pt(9)])
                hull3 = cv2.convexHull(pts3)
                cv2.fillPoly(mask3, [hull3], 255)
                hulls.append(hull3)
                
                # Area 4: Celah Manis (16,13) - Kelingking (20,17)
                pts4 = np.array([get_pt(16), get_pt(20), get_pt(17), get_pt(13)])
                hull4 = cv2.convexHull(pts4)
                cv2.fillPoly(mask4, [hull4], 255)
                hulls.append(hull4)
                
                # Area 5: Telapak Tangan (Pergelangan ke pangkal jari)
                pts5 = np.array([get_pt(0), get_pt(1), get_pt(5), get_pt(9), get_pt(13), get_pt(17)])
                hull5 = cv2.convexHull(pts5)
                cv2.fillPoly(mask5, [hull5], 255)
                hulls.append(hull5)

        # 2. Proses JIKA terdeteksi DUA tangan (efek jembatan antar tangan)
        if len(all_hand_landmarks) == 2:
            # Fungsi pembantu untuk mengambil koordinat dari tangan tertentu (0 atau 1)
            def get_hand_pt(hand_idx, lm_idx):
                l = all_hand_landmarks[hand_idx].landmark[lm_idx]
                return (int(l.x * w), int(l.y * h))

            # PITA 1 RAKSASA (Antar Jempol dan Telunjuk kedua tangan)
            # Menarik garis keliling: Jempol Tangan 1 -> Jempol Tangan 2 -> Telunjuk Tangan 2 -> Telunjuk Tangan 1
            pts_i1 = np.array([get_hand_pt(0,4), get_hand_pt(1,4), get_hand_pt(1,8), get_hand_pt(0,8)])
            cv2.fillPoly(mask_inter1, [pts_i1], 255)
            hulls.append(pts_i1)

            # PITA 2 RAKSASA (Antar Telunjuk dan Jari Tengah)
            pts_i2 = np.array([get_hand_pt(0,8), get_hand_pt(1,8), get_hand_pt(1,12), get_hand_pt(0,12)])
            cv2.fillPoly(mask_inter2, [pts_i2], 255)
            hulls.append(pts_i2)

            # PITA 3 RAKSASA (Antar Jari Tengah dan Jari Manis)
            pts_i3 = np.array([get_hand_pt(0,12), get_hand_pt(1,12), get_hand_pt(1,16), get_hand_pt(0,16)])
            cv2.fillPoly(mask_inter3, [pts_i3], 255)
            hulls.append(pts_i3)

            # Jembatan Antar Kelingking (Tip 20 & DIP 19)
            pts_i5 = np.array([get_hand_pt(0,20), get_hand_pt(0,19), get_hand_pt(1,19), get_hand_pt(1,20)])
            hull_i5 = cv2.convexHull(pts_i5)
            cv2.fillPoly(mask_inter5, [hull_i5], 255)
            hulls.append(hull_i5)


        # --- PERSIAPAN EFEK VISUAL ---
        # 1. Thermal (Panas)
        effect1 = cv2.applyColorMap(frame, cv2.COLORMAP_JET)
        
        # 2. Neon Invert (Negatif)
        effect2 = cv2.bitwise_not(frame)
        
        # 3. Hologram Wireframe (Menggantikan Static Noise)
        # Deteksi tepi (edge detection) lalu beri warna Cyan neon
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)
        edges = cv2.Canny(blurred_frame, 50, 150)
        effect3 = np.zeros_like(frame) # Latar hitam
        effect3[edges > 0] = [255, 255, 0] # Garis tepi warna Cyan (B=255, G=255, R=0)
        
        # 4. Cyber Glitch (RGB Split)
        shift = 20
        b, g, r = cv2.split(frame)
        effect4 = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
        
        # 5. Vaporwave Duotone (Menggantikan Retro Pixelate)
        # Gradasi sinematik campuran Cyan dan Magenta
        effect5 = cv2.applyColorMap(frame, cv2.COLORMAP_COOL)

        output = frame.copy()
        
        # --- PENERAPAN MASKER ---
        # Terapkan efek pada masker intra-hand (satu tangan)
        output = np.where(mask1[:, :, None] == 255, effect1, output)
        output = np.where(mask2[:, :, None] == 255, effect2, output)
        output = np.where(mask3[:, :, None] == 255, effect3, output)
        output = np.where(mask4[:, :, None] == 255, effect4, output)
        output = np.where(mask5[:, :, None] == 255, effect5, output)

        # Terapkan efek yang SAMA pada masker inter-hand (jembatan antar dua tangan)
        output = np.where(mask_inter1[:, :, None] == 255, effect1, output) # Jempol-Jempol (Thermal)
        output = np.where(mask_inter2[:, :, None] == 255, effect2, output) # Telunjuk-Telunjuk (Neon)
        output = np.where(mask_inter3[:, :, None] == 255, effect3, output) # Tengah-Tengah (Noise)
        output = np.where(mask_inter4[:, :, None] == 255, effect4, output) # Manis-Manis (Glitch)
        output = np.where(mask_inter5[:, :, None] == 255, effect5, output) # Kelingking-Kelingking (Pixelate)

        # Kotak background untuk teks
        cv2.rectangle(output, (10, 10), (520, 60), (0, 0, 0), -1)
        # Teks status efek
        status_text = "Status: Menunggu Tangan..."
        if len(all_hand_landmarks) == 1:
            status_text = "Status: 1 Tangan (Efek Jaring Aktif)"
        elif len(all_hand_landmarks) == 2:
            status_text = "Status: 2 Tangan (Efek Jembatan Tersambung!)"
            
        cv2.putText(output, status_text, (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Tampilkan hasil akhir
        cv2.imshow('HoloMask VFX - Connected Hands', output)

        # --- KONTROL KEYBOARD ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    # Bersihkan memori saat aplikasi ditutup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()