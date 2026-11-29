#include "esp_camera.h"

#include <WiFi.h>

#include <WebServer.h>

#include <ESP32Servo.h>



const char* ssid = "YOUR_WIFI_NAME";

const char* password = "YOUR_WIFI_PASSWORD";



WebServer server(80);

Servo panServo;

Servo tiltServo;



// Available GPIO pins when SD card is not in use

const int PAN_PIN = 12;

const int TILT_PIN = 13;



int currentPan = 90;

int currentTilt = 90;



void handleControl() {

if (server.hasArg("pan")) currentPan = server.arg("pan").toInt();

if (server.hasArg("tilt")) currentTilt = server.arg("tilt").toInt();


// Constrain servo limits to protect 3D mount

currentPan = constrain(currentPan, 20, 160);

currentTilt = constrain(currentTilt, 30, 150);


panServo.write(currentPan);

tiltServo.write(currentTilt);


server.send(200, "text/plain", "OK");

}



void setup() {

Serial.begin(115200);


// 1. Attach Servos

ESP32PWM::allocateTimer(0);

ESP32PWM::allocateTimer(1);

panServo.setPeriodHertz(50);

tiltServo.setPeriodHertz(50);

panServo.attach(PAN_PIN, 500, 2400);

tiltServo.attach(TILT_PIN, 500, 2400);

panServo.write(currentPan);

tiltServo.write(currentTilt);



// 2. Connect to Wi-Fi

WiFi.begin(ssid, password);

while (WiFi.status() != WL_CONNECTED) { delay(500); }

Serial.print("ESP32-CAM IP Address: ");

Serial.println(WiFi.localIP());



// 3. Register Servo Control Route

server.on("/control", handleControl);


// 4. Start Camera Stream Server (Using standard CameraWebServer example logic)

// ... initialize camera configuration ...

server.begin();

}



void loop() {

server.handleClient();

}
