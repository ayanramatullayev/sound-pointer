/*
  SOUND POINTER - wristband firmware (Arduino Nano ESP32)

  Receives alerts from the laptop (ears.py) over Wi-Fi:
      http://soundpointer.local/alert?sound=doorbell&dir=left&score=0.93
      http://soundpointer.local/text?t=Hi%2C%20I%20have%20a%20parcel     (Live Captions)
  and shows them on the 0.96" OLED, buzzes the vibration motor, and lets you
  dismiss with the touch sensor.

  WIRING (3.3 V logic)
      OLED   VCC -> 3V3     GND -> GND     SDA -> A4     SCL -> A5
      Vibration motor module (Grove 108020121):
             VCC -> VBUS (5 V, motor is weak at 3.3 V)   GND -> GND   SIG -> D2
      Touch sensor module (Grove 101020746):
             VCC -> 3V3     GND -> GND     SIG -> D3

  ARDUINO IDE SETUP (once)
      1. Boards Manager: install "Arduino ESP32 Boards", pick "Arduino Nano ESP32".
      2. Library Manager: install "Adafruit SSD1306" and "Adafruit GFX Library".
      3. Fill in WIFI_SSID / WIFI_PASS below (phone hotspot recommended, see README).
         The ESP32 only sees 2.4 GHz Wi-Fi. iPhone hotspot: turn on "Maximise Compatibility".
         The Mac, the Pi and the wristband must all be on this same network.
      4. Tools > Board: "Arduino Nano ESP32", Tools > Pin Numbering: "By Arduino pin (default)".
      5. Upload. The OLED shows the address it is reachable at (also printed in Serial Monitor, 115200).
      6. On the Mac: python ears.py run --wrist http://soundpointer.local
         (or the IP shown on the OLED, e.g. --wrist http://172.20.10.5)

  USE
      - Alert on screen: tap = dismiss.   - Idle: tap = show the last 4 events.
      - Hold the touch pad 2 s while idle = self test (buzz + demo alert).
*/

#include <WiFi.h>
#include <ESPmDNS.h>
#include <WebServer.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ----------------------------- CONFIG ------------------------------------ //
const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* HOSTNAME  = "soundpointer";   // -> http://soundpointer.local

const int PIN_VIB   = D2;
const int PIN_TOUCH = D3;
const uint8_t OLED_ADDR = 0x3C;           // some modules use 0x3D

// Reachy's left is the person's RIGHT when they face the robot. Set to 1 to
// mirror left/right so the arrow is correct for someone facing Reachy.
#define MIRROR_LR 0

const unsigned long ALERT_REPEAT_MS = 6000;   // buzz again while undismissed
const int           ALERT_MAX_BUZZ  = 4;      // ...up to this many times total
const unsigned long ALERT_TIMEOUT_MS = 30000; // auto-clear after this long
// -------------------------------------------------------------------------- //

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
WebServer server(80);

struct Event { char sound[16]; char dir[8]; unsigned long t; };
Event events[4];
int eventCount = 0;

enum Mode { MODE_BOOT, MODE_IDLE, MODE_ALERT, MODE_LOG, MODE_TEXT };
Mode mode = MODE_BOOT;

char curSound[16] = "";
char curDir[8] = "";
float curScore = 0;
unsigned long alertStart = 0, lastBuzzStart = 0;
int buzzCount = 0;
unsigned long lastDraw = 0;
bool wifiOk = false;
bool mdnsOk = false;
unsigned long lastReconnect = 0;
char capText[200] = "";          // last caption (what a visitor said)
unsigned long textStart = 0;
const unsigned long TEXT_SHOW_MS = 20000;

// ------------------------- vibration patterns ----------------------------- //
// Each pattern: {on_ms, off_ms, on_ms, off_ms, ...} ended by 0.
struct Pattern { const char* name; uint16_t steps[12]; };
const Pattern PATTERNS[] = {
  {"doorbell", {180, 120, 180, 0}},                       // ding-dong
  {"knock",    {70, 90, 70, 90, 70, 0}},                  // tap tap tap
  {"phone",    {120, 80, 120, 80, 120, 80, 120, 80, 120, 0}},
  {"alarm",    {900, 150, 900, 0}},                       // long and urgent
  {"kettle",   {350, 150, 350, 0}},
  {"name",     {120, 200, 400, 0}},
  {"unknown",  {500, 0}},
  {"text",     {80, 80, 80, 0}},                          // short double tick: someone talked
};
const uint16_t DEFAULT_STEPS[12] = {250, 150, 250, 0};

const uint16_t* stepsFor(const char* s) {
  for (const auto& p : PATTERNS) if (strcmp(p.name, s) == 0) return p.steps;
  return DEFAULT_STEPS;
}

// non-blocking vibration player
const uint16_t* vibSteps = nullptr;
int vibIdx = 0;
unsigned long vibStepStart = 0;
bool vibRunning = false;

void vibStart(const uint16_t* steps) {
  vibSteps = steps; vibIdx = 0; vibStepStart = millis(); vibRunning = true;
  digitalWrite(PIN_VIB, HIGH);
}
void vibStop() { vibRunning = false; digitalWrite(PIN_VIB, LOW); }
void vibUpdate() {
  if (!vibRunning) return;
  unsigned long now = millis();
  if (now - vibStepStart < vibSteps[vibIdx]) return;
  vibIdx++;
  if (vibIdx >= 12 || vibSteps[vibIdx] == 0) { vibStop(); return; }
  vibStepStart = now;
  digitalWrite(PIN_VIB, (vibIdx % 2 == 0) ? HIGH : LOW);
}

// ------------------------------ icons ------------------------------------- //
// Simple pictures drawn from shapes, centred at (cx, cy), about 30 px wide.
void iconBell(int cx, int cy) {
  oled.fillCircle(cx, cy - 4, 9, SSD1306_WHITE);
  oled.fillRect(cx - 9, cy - 4, 19, 10, SSD1306_WHITE);
  oled.fillRect(cx - 12, cy + 6, 25, 3, SSD1306_WHITE);
  oled.fillCircle(cx, cy + 12, 3, SSD1306_WHITE);
  oled.fillRect(cx - 1, cy - 15, 3, 4, SSD1306_WHITE);
}
void iconKnock(int cx, int cy) {            // door with knob and "tap" marks
  oled.drawRect(cx - 9, cy - 15, 19, 30, SSD1306_WHITE);
  oled.fillCircle(cx + 5, cy + 1, 2, SSD1306_WHITE);
  oled.drawLine(cx - 15, cy - 6, cx - 12, cy - 4, SSD1306_WHITE);
  oled.drawLine(cx - 16, cy + 1, cx - 12, cy + 1, SSD1306_WHITE);
  oled.drawLine(cx - 15, cy + 8, cx - 12, cy + 6, SSD1306_WHITE);
}
void iconPhone(int cx, int cy) {
  oled.drawRoundRect(cx - 8, cy - 15, 17, 30, 3, SSD1306_WHITE);
  oled.fillRect(cx - 5, cy - 10, 11, 16, SSD1306_WHITE);
  oled.fillCircle(cx, cy + 11, 2, SSD1306_WHITE);
  oled.drawLine(cx - 14, cy - 8, cx - 14, cy + 2, SSD1306_WHITE);   // ring waves
  oled.drawLine(cx + 14, cy - 8, cx + 14, cy + 2, SSD1306_WHITE);
}
void iconAlarm(int cx, int cy) {            // warning triangle with "!"
  oled.drawTriangle(cx, cy - 15, cx - 15, cy + 13, cx + 15, cy + 13, SSD1306_WHITE);
  oled.fillRect(cx - 1, cy - 6, 3, 10, SSD1306_WHITE);
  oled.fillRect(cx - 1, cy + 7, 3, 3, SSD1306_WHITE);
}
void iconKettle(int cx, int cy) {
  oled.fillRoundRect(cx - 10, cy - 4, 20, 17, 4, SSD1306_WHITE);
  oled.fillRect(cx + 9, cy - 1, 7, 3, SSD1306_WHITE);                // spout
  oled.drawCircle(cx - 13, cy + 4, 5, SSD1306_WHITE);                // handle
  oled.drawLine(cx - 4, cy - 9, cx - 2, cy - 14, SSD1306_WHITE);     // steam
  oled.drawLine(cx + 3, cy - 9, cx + 5, cy - 14, SSD1306_WHITE);
}
void iconUnknown(int cx, int cy) {          // big question mark
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(4);
  oled.setCursor(cx - 11, cy - 15);
  oled.print("?");
  oled.setTextSize(1);
}
void iconSpeaker(int cx, int cy) {          // generic sound
  oled.fillRect(cx - 12, cy - 5, 8, 10, SSD1306_WHITE);
  oled.fillTriangle(cx - 4, cy - 5, cx + 5, cy - 14, cx + 5, cy + 14, SSD1306_WHITE);
  oled.fillTriangle(cx - 4, cy + 5, cx + 5, cy + 14, cx + 5, cy - 14, SSD1306_WHITE);
  oled.drawCircle(cx + 5, cy, 9, SSD1306_WHITE);
}
void drawIcon(const char* s, int cx, int cy) {
  if (!strcmp(s, "doorbell")) iconBell(cx, cy);
  else if (!strcmp(s, "knock")) iconKnock(cx, cy);
  else if (!strcmp(s, "phone")) iconPhone(cx, cy);
  else if (!strcmp(s, "alarm")) iconAlarm(cx, cy);
  else if (!strcmp(s, "kettle")) iconKettle(cx, cy);
  else if (!strcmp(s, "unknown")) iconUnknown(cx, cy);
  else iconSpeaker(cx, cy);
}

// ---------------------------- direction ----------------------------------- //
const char* dirText(const char* d) {
  bool l = !strcmp(d, "left"), r = !strcmp(d, "right");
#if MIRROR_LR
  if (l) return "RIGHT";
  if (r) return "LEFT";
#else
  if (l) return "LEFT";
  if (r) return "RIGHT";
#endif
  if (!strcmp(d, "front")) return "AHEAD";
  return "";
}
void drawArrow(const char* d, int cx, int cy) {
  const char* t = dirText(d);
  if (!strcmp(t, "LEFT")) {
    oled.fillTriangle(cx - 14, cy, cx + 2, cy - 12, cx + 2, cy + 12, SSD1306_WHITE);
    oled.fillRect(cx + 2, cy - 5, 12, 11, SSD1306_WHITE);
  } else if (!strcmp(t, "RIGHT")) {
    oled.fillTriangle(cx + 14, cy, cx - 2, cy - 12, cx - 2, cy + 12, SSD1306_WHITE);
    oled.fillRect(cx - 14, cy - 5, 12, 11, SSD1306_WHITE);
  } else if (!strcmp(t, "AHEAD")) {
    oled.fillTriangle(cx, cy - 14, cx - 12, cy + 2, cx + 12, cy + 2, SSD1306_WHITE);
    oled.fillRect(cx - 5, cy + 2, 11, 12, SSD1306_WHITE);
  }
}

// ----------------------------- screens ------------------------------------ //
void centerText(const char* s, int y, int size) {
  int16_t x1, y1; uint16_t w, h;
  oled.setTextSize(size);
  oled.getTextBounds(s, 0, 0, &x1, &y1, &w, &h);
  oled.setCursor((128 - (int)w) / 2, y);
  oled.print(s);
}

void upper(char* s) { for (; *s; s++) if (*s >= 'a' && *s <= 'z') *s -= 32; }

void drawBoot(const char* line1, const char* line2) {
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  centerText("SOUND POINTER", 4, 1);
  oled.drawFastHLine(0, 15, 128, SSD1306_WHITE);
  centerText(line1, 24, 1);
  centerText(line2, 40, 1);
  oled.display();
}

void drawIdle() {
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  centerText("LISTENING", 10, 2);
  oled.drawFastHLine(20, 32, 88, SSD1306_WHITE);
  centerText(wifiOk ? "Reachy is connected" : "Wi-Fi lost...", 40, 1);
  char buf[24];
  snprintf(buf, sizeof(buf), "events: %d  (tap=log)", eventCount);
  centerText(buf, 54, 1);
  oled.display();
}

void drawAlert(bool flash) {
  char name[16]; strncpy(name, curSound, sizeof(name)); name[15] = 0; upper(name);
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  int size = strlen(name) <= 10 ? 2 : 1;
  centerText(name, size == 2 ? 2 : 6, size);
  oled.drawFastHLine(0, 20, 128, SSD1306_WHITE);
  drawIcon(curSound, 30, 43);
  drawArrow(curDir, 96, 38);
  const char* t = dirText(curDir);
  if (*t) { oled.setTextSize(1); oled.setCursor(96 - (int)strlen(t) * 3, 56); oled.print(t); }
  if (flash) oled.drawRect(0, 0, 128, 64, SSD1306_WHITE);
  oled.display();
}

void drawLog() {
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);
  oled.setCursor(0, 0); oled.print("RECENT SOUNDS");
  oled.drawFastHLine(0, 10, 128, SSD1306_WHITE);
  if (eventCount == 0) { oled.setCursor(0, 24); oled.print("nothing yet"); }
  for (int i = 0; i < eventCount && i < 4; i++) {
    char name[16]; strncpy(name, events[i].sound, 16); name[15] = 0; upper(name);
    unsigned long s = (millis() - events[i].t) / 1000;
    char ago[12];
    if (s < 90) snprintf(ago, sizeof(ago), "%lus", s);
    else snprintf(ago, sizeof(ago), "%lum", s / 60);
    oled.setCursor(0, 14 + i * 12); oled.print(name);
    oled.setCursor(78, 14 + i * 12); oled.print(dirText(events[i].dir));
    oled.setCursor(104, 14 + i * 12); oled.print(ago);
  }
  oled.display();
}

// Caption: word-wrapped, up to 5 lines of 21 characters (keeps the end if it is longer)
void drawText() {
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);
  oled.setCursor(0, 0); oled.print("THEY SAID:");
  oled.drawFastHLine(0, 10, 128, SSD1306_WHITE);
  const int W = 21, ROWS = 5;
  char lines[12][W + 1]; int n = 0;
  const char* p = capText;
  while (*p && n < 12) {
    while (*p == ' ') p++;
    if (!*p) break;
    int len = strlen(p);
    int take = len <= W ? len : W;
    if (len > W) { int k = W; while (k > 0 && p[k] != ' ') k--; if (k > 0) take = k; }
    strncpy(lines[n], p, take); lines[n][take] = 0; n++;
    p += take;
  }
  int first = n > ROWS ? n - ROWS : 0;
  for (int i = first; i < n; i++) { oled.setCursor(0, 13 + (i - first) * 10); oled.print(lines[i]); }
  oled.display();
}

// ------------------------------ alerts ------------------------------------ //
void pushEvent(const char* sound, const char* dir) {
  for (int i = 3; i > 0; i--) events[i] = events[i - 1];
  strncpy(events[0].sound, sound, 15); events[0].sound[15] = 0;
  strncpy(events[0].dir, dir, 7); events[0].dir[7] = 0;
  events[0].t = millis();
  if (eventCount < 4) eventCount++;
}

void startAlert(const char* sound, const char* dir, float score) {
  strncpy(curSound, sound, 15); curSound[15] = 0;
  strncpy(curDir, dir, 7); curDir[7] = 0;
  curScore = score;
  pushEvent(curSound, curDir);
  mode = MODE_ALERT;
  alertStart = millis();
  lastBuzzStart = millis();
  buzzCount = 1;
  vibStart(stepsFor(curSound));
  drawAlert(true);
}

void endAlert() { vibStop(); mode = MODE_IDLE; drawIdle(); }

// ------------------------------ web server -------------------------------- //
void handleAlert() {
  String s = server.hasArg("sound") ? server.arg("sound") : "unknown";
  String d = server.hasArg("dir") ? server.arg("dir") : "";
  float sc = server.hasArg("score") ? server.arg("score").toFloat() : 0;
  s.toLowerCase(); d.toLowerCase();
  startAlert(s.c_str(), d.c_str(), sc);
  server.send(200, "text/plain", "ok");
}
void handleText() {
  String t = server.hasArg("t") ? server.arg("t") : "";
  t.trim();
  if (t.length() == 0) { server.send(400, "text/plain", "missing t"); return; }
  // keep plain ASCII (the OLED font has no umlauts): ae/oe/ue/ss
  t.replace("\xC3\xA4", "ae"); t.replace("\xC3\xB6", "oe"); t.replace("\xC3\xBC", "ue");
  t.replace("\xC3\x84", "Ae"); t.replace("\xC3\x96", "Oe"); t.replace("\xC3\x9C", "Ue"); t.replace("\xC3\x9F", "ss");
  strncpy(capText, t.c_str(), sizeof(capText) - 1); capText[sizeof(capText) - 1] = 0;
  if (mode != MODE_ALERT) {          // a sound alert stays on top; the caption waits in capText
    mode = MODE_TEXT; textStart = millis(); drawText();
  }
  vibStart(stepsFor("text"));
  server.send(200, "text/plain", "ok");
}
void handleClear()  { endAlert(); server.send(200, "text/plain", "cleared"); }
void handleStatus() {
  String j = "{\"mode\":" + String((int)mode) + ",\"events\":" + String(eventCount) +
             ",\"ip\":\"" + WiFi.localIP().toString() + "\"}";
  server.send(200, "application/json", j);
}

// ------------------------------- touch ------------------------------------ //
bool touchWas = false;
unsigned long touchDown = 0;
bool longDone = false;

void handleTouch() {
  bool t = digitalRead(PIN_TOUCH) == HIGH;
  unsigned long now = millis();
  if (t && !touchWas) { touchDown = now; longDone = false; }
  if (t && !longDone && now - touchDown > 2000 && mode == MODE_IDLE) {   // self test
    longDone = true;
    startAlert("doorbell", "left", 1.0);
  }
  if (!t && touchWas && !longDone && now - touchDown > 40) {              // tap on release
    if (mode == MODE_ALERT) endAlert();
    else if (mode == MODE_TEXT) { mode = MODE_IDLE; drawIdle(); }
    else if (mode == MODE_IDLE) { mode = MODE_LOG; drawLog(); }
    else if (mode == MODE_LOG) { mode = MODE_IDLE; drawIdle(); }
  }
  touchWas = t;
}

// -------------------------------- setup ----------------------------------- //
void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(HOSTNAME);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long t0 = millis();
  int dots = 0;
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    char buf[24]; snprintf(buf, sizeof(buf), "Wi-Fi%.*s", (dots++ % 4), "...");
    drawBoot(buf, WIFI_SSID);
    delay(300);
  }
  wifiOk = WiFi.status() == WL_CONNECTED;
}

void setup() {
  pinMode(PIN_VIB, OUTPUT); digitalWrite(PIN_VIB, LOW);
  pinMode(PIN_TOUCH, INPUT);
  Serial.begin(115200);
  Wire.begin();   // Nano ESP32 default: SDA = A4, SCL = A5
  if (!oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    Serial.println("OLED not found (check wiring / address 0x3C vs 0x3D)");
    for (;;) { digitalWrite(PIN_VIB, HIGH); delay(80); digitalWrite(PIN_VIB, LOW); delay(400); }
  }
  oled.setRotation(0);   // set to 2 if you wear it upside down
  drawBoot("starting...", "");
  connectWifi();
  // the web server runs even if Wi-Fi is not there yet; it answers once Wi-Fi connects
  server.on("/alert", handleAlert);
  server.on("/text", handleText);
  server.on("/clear", handleClear);
  server.on("/status", handleStatus);
  server.on("/ping", []() { server.send(200, "text/plain", "pong"); });
  server.begin();
  if (wifiOk) {
    mdnsOk = MDNS.begin(HOSTNAME);
    String ip = WiFi.localIP().toString();
    String url = String("http://") + HOSTNAME + ".local";
    drawBoot(url.c_str(), ip.c_str());
    Serial.println(url); Serial.println(ip);
    vibStart(stepsFor("name"));
    delay(2500);
  } else {
    drawBoot("Wi-Fi FAILED", "check name/password");
    delay(3000);
  }
  mode = MODE_IDLE;
  drawIdle();
}

// --------------------------------- loop ----------------------------------- //
void loop() {
  server.handleClient();
  vibUpdate();
  handleTouch();
  unsigned long now = millis();

  bool ok = WiFi.status() == WL_CONNECTED;
  if (ok != wifiOk) {
    wifiOk = ok;
    if (ok && !mdnsOk) mdnsOk = MDNS.begin(HOSTNAME);
    if (ok) Serial.println(WiFi.localIP());
    if (mode == MODE_IDLE) drawIdle();
  }
  if (!ok && now - lastReconnect > 5000) { lastReconnect = now; WiFi.reconnect(); }

  if (mode == MODE_ALERT) {
    if (now - lastBuzzStart > ALERT_REPEAT_MS && buzzCount < ALERT_MAX_BUZZ && !vibRunning) {
      lastBuzzStart = now; buzzCount++;
      vibStart(stepsFor(curSound));
    }
    if (now - lastDraw > 400) { lastDraw = now; drawAlert((now / 400) % 2 == 0); }
    if (now - alertStart > ALERT_TIMEOUT_MS) endAlert();
  } else if (mode == MODE_TEXT) {
    if (now - textStart > TEXT_SHOW_MS) { mode = MODE_IDLE; drawIdle(); }
  } else if (mode == MODE_LOG && now - lastDraw > 1000) {
    lastDraw = now; drawLog();
  } else if (mode == MODE_IDLE && now - lastDraw > 2000) {
    lastDraw = now; drawIdle();
  }
}
