#Deteksi Jari menggunakan OpenCv dan mediapipe
import cv2 #import dulu library opencv, jangan lupa install dulu (pip install opencv-python)
import mediapipe as mp #import library mediapipe, jangan lupa install dulu (pip install mediapipe)

#Inisialisasi Kamera dan model tangan kita
cap = cv2.VideoCapture(0) #untuk mengaktifkan kamera bawaan atau internal
mp_hands = mp.solutions.hands #untuk mendeteksi tangan kita
hands = mp_hands.Hands() #mendeteksi tangan menggunakan mediapipe
mp_Draw = mp.solutions.drawing_utils #untuk menggambar titik titik tangan kita
finger_coords = [(8,6), (12,10), (16,14), (20,18)] #untuk jari
thumb_coords = (4,2) #untuk ibu jari

while True: #jika benar
    success, img = cap.read() ##terbca kameranya
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) #ini untuk mengubah warna dari bgr ke rgb makanya bgr2rgb
    results = hands.process(imgRGB) #ini untuk memproses hasil dari kameranya
    multiLandmarks = results.multi_hand_landmarks #ini untuk deteksi banyaknya tangan 
    if multiLandmarks: #jika ada tangan yang terdeteksi
        handList = [] #buat list tangannya
        for handles in multiLandmarks: #untuk setiap tangan yang terdeteksi
            mp_Draw.draw_landmarks(img, handles, mp_hands.HAND_CONNECTIONS) #untuk menggambar titik titik tangan yaang terlihat di kamera nanti
            for id, lm in enumerate(handles.landmark): #untuk setiap dan gambar titik titiknya akan diambil
                h, w, c = img.shape #ini untuk mendapatkan tinggi, lebar, dan channel dari gambar
                cx, cy = int(lm.x * w), int(lm.y * h) #ini untuk mendapatkan koordinat x dan y dari titik tangan
                handList.append((id, cx, cy)) #ini untuk menambahkan id dan koordinat x dan y ke dalam list tangan
                for point in handList:  #untuk setiap titik di list tangan
                    cv2.circle(img, (point[1], point[2]), 5, (255, 0, 0), cv2.FILLED) #ini untuk menggambar titik titiknya di kamera
                    appcount = 0 #ini untuk menghitung jari yang terdeteksi
        for coord in finger_coords: #untuk setiap koordinat jari
            if handList[coord[0]][2] < handList[coord[1]][2]: #jika koordinat y jari lebih kecil dari koordinat y sendi jari
                appcount += 1 #maka jari terhitung
        if handList[thumb_coords[0]][1] > handList[coord[1]][1]: #jika koordinat x ibu jari lebih besar dari koordinat x sendi ibu jari
            appcount += 1 #maka ibu jari terhitung

        cv2.putText(img, str(appcount), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3) #ini untuk menampilkan jumlah jari yang terdeteksi di kamera

    cv2.imshow("Image", img) #ini untuk menampilkan gambar di kamera
    cv2.waitKey(1) #ini untuk menunggu tombol ditekan