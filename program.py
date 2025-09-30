import cv2
import time 
import pyautogui
import webbrowser
import os 

def send_wp_message():
    phone_number = "+90 5318216752"
    timestamp = time.strftime("%d %H:%M")
    message = f"Hareket Algilandi! Tarih/Saat: {timestamp}"
    web_url = f"https://web.whatsapp.com/send?phone={phone_number}&text={message}"

    try:
        print(f"[INFO] Whatsapp üzerinden mesaj gönderiliyor: {message}")
        webbrowser.open(web_url)
        time.sleep(5)
        pyautogui.press("enter")
        time.sleep(2)
        pyautogui.hotkey("ctrl","w")
        time.sleep(2)
        print(f"[INFO] Whatsapp mesaji gönderildi!")

    except Exception as e:
        print("[ERROR] Whatsapp gönderiminde hata oluştu:", e)
        return False
    


def main():
    pyautogui.PAUSE = 1.5
    cap = cv2.VideoCapture(0) # 0. indexli kamerayı bağla

    if not cap.isOpened():
        print("[ERROR] Kamera açilamadi.")
        return
    
    # MOG 2 ALGORİTMASI (TAMAMEN EZBER KODDUR)

    backSub = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold= 25,  # hassasiyet ayarıdır ne kadar düşürürsen o kadar detaycılaşır
        detectShadows=True # gölgeleri algıla
    )

    last_motion_time = 0
    cooldown = 10 # her bi mesaj arası bu kadar beklesin ki üst üste binip hata vermesin

    while True:
        ret, frame = cap.read() # eğer kameradan veri alabilirsen frame içine at alamazsan ret içine at
        # ret 0 veya 1 olarak return eder.

        if not ret:
            print("[ERROR] Kamera görüntüsü alinamadi.")
            break
    

        # hareketi algılama algoritması
        fgMask = backSub.apply(frame) # arka planı ayır
        _ , thresh = cv2.threshold(fgMask, 250, 255, cv2.THRESH_BINARY)
        # veriyi koydun (fgmask) , 250-255 renk skalası arasında değerlendir
        # 250'nin altındaysa siyah, üstündeyse beyazdır.
        # cv2.thresh binary = 2li sisteme çevir (siyah ve beyaz)


        # gürültü ve titreşimi temizlemek için:
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)
        # dilate = gürültü sil ve küçük boşluk doldur (dilate = genişletme)
        # erode = thresh'i güncellemek istiyorum (gürültüleri analiz eder)
        # yukarıdaki thresh'i al erode içine koy, none yazarak
        # ekstra bir düzeltme yapma
        # iterations = 2 ise fotoğrafta şu kadar alanda gürültü varsa algıla demek
        # eğer iterations değeri artarsa daha fazla bir harekette anca algılar!

        # hareket eden bölgeelrin sınırlarını öğrenmek için (ezber koddur):
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,  cv2.CHAIN_APPROX_SIMPLE)
        motion_detected = False

        for contour in contours:
            # çok küçük hareketleri görmezden gelmek için
            if cv2.contourArea(contour) < 1500:
                continue
            motion_detected = True
            break

        # şu an ki zamanı al
        current_time = time.time()

        # hareket varsa cooldown süresini kontrol et 
        # eğer bekleme süresinden büyükse mesajı yolla
        if motion_detected and (current_time - last_motion_time > cooldown):
            print("[INFO] Hareket Algilandi!")
        # wp mesajını gönder

            if send_wp_message():
                last_motion_time = current_time #son hareket zamanını karşı tarafa yolla
                # ekrana yazmak için
                cv2.putText(frame, "Hareket Algilandi", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            else: 
                print("[WARNING] Whatsapp Mesaji Gönderilemedi!")
                time.sleep(5)
        
        else:
            cv2.putText(frame, "Hareket Algilanmadi.", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        # kamerayı görmek için
        cv2.imshow("Kamera", frame)
        cv2.imshow("Hareket Maskesi", thresh)


        # çıkış için q tuşu
        if cv2.waitKey(1) & 0xFF == ord("q"):
           break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
