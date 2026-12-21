/**
 * AI RADAR — NON-BLOCKING PROCESSING DASHBOARD
 * Processing 4 — Java Mode
 *
 * Python packet format:
 * angle,distance,threat,label,confidence\n
 *
 * Example:
 * 90,24.0,MEDIUM,person,0.873
 *
 * Run Processing first, then ai_radar.py.
 */

import processing.net.*;
import java.util.Locale;

final int PORT = 5005;
final float MAX_RANGE_CM = 200.0;

Server server;
Client client;

float scanAngle = 90;
float rangeCm = -1;
float confidence = 0;

String threat = "UNKNOWN";
String objectName = "Waiting for Python";
String connection = "Listening on port 5005";
String lastUpdated = "No packets yet";

int packets = 0;
int badPackets = 0;
int lastPacketAt = -1;

PFont titleFont;
PFont normalFont;
PFont smallFont;

void settings() {
  size(1000, 650, P2D);
  smooth(2);
}

void setup() {
  surface.setTitle("AI Radar - Non-Blocking Dashboard");
  surface.setResizable(true);

  titleFont = createFont("Arial Bold", 24, true);
  normalFont = createFont("Arial", 15, true);
  smallFont = createFont("Arial", 12, true);

  try {
    server = new Server(this, PORT);
    println("Dashboard listening on port " + PORT);
  } catch (Exception e) {
    connection = "SERVER ERROR";
    println("Server error: " + e.getMessage());
  }
}

void draw() {
  background(9, 15, 28);

  pollNetwork();

  drawHeader();
  drawRadar();
  drawStatusPanel();
  drawFooter();
}

// Read only available data. Never wait for new network data.
void pollNetwork() {
  if (server == null) return;

  try {
    Client incoming = server.available();

    if (incoming != null) {
      if (client != null && client != incoming) {
        client.stop();
      }

      client = incoming;
      connection = "Python connected";
      println("Python connected.");
    }

    if (client == null) return;

    while (client != null && client.available() > 0) {
      String line = client.readStringUntil('\n');

      if (line == null) break;

      line = trim(line);

      if (line.length() == 0) continue;

      if (parsePacket(line)) {
        packets++;
        lastPacketAt = millis();

        lastUpdated =
          nf(hour(), 2) + ":" +
          nf(minute(), 2) + ":" +
          nf(second(), 2);
      } else {
        badPackets++;
        println("Invalid packet: " + line);
      }
    }

    if (client != null && !client.active()) {
      client.stop();
      client = null;
      connection = "Disconnected - waiting for Python";
    }

  } catch (Exception e) {
    println("Network error: " + e.getMessage());

    try {
      if (client != null) client.stop();
    } catch (Exception ignored) {}

    client = null;
    connection = "Connection reset - waiting";
  }
}

boolean parsePacket(String line) {
  String[] parts = split(line, ',');

  if (parts == null || parts.length < 5) {
    return false;
  }

  try {
    float newAngle =
      Float.parseFloat(trim(parts[0]));

    float newDistance =
      Float.parseFloat(trim(parts[1]));

    String newThreat =
      trim(parts[2]).toUpperCase(Locale.US);

    String newLabel = trim(parts[3]);

    float newConfidence =
      Float.parseFloat(trim(parts[4]));

    if (Float.isNaN(newAngle) ||
        Float.isInfinite(newAngle) ||
        Float.isNaN(newDistance) ||
        Float.isInfinite(newDistance) ||
        Float.isNaN(newConfidence) ||
        Float.isInfinite(newConfidence)) {
      return false;
    }

    scanAngle = constrain(newAngle, 0, 180);
    rangeCm = newDistance;
    threat = newThreat;

    objectName = newLabel.length() > 0
      ? newLabel
      : "No detection";

    confidence = constrain(newConfidence, 0, 1);

    return true;

  } catch (Exception e) {
    return false;
  }
}

void drawHeader() {
  fill(235, 242, 255);
  textFont(titleFont);
  text("AI RADAR DASHBOARD", 24, 38);

  fill(145, 163, 190);
  textFont(smallFont);
  text("ULTRASONIC SCANNER + AI DETECTION", 26, 60);

  fill(connection.equals("Python connected")
    ? color(65, 210, 145)
    : color(255, 190, 70));

  ellipse(width - 245, 31, 9, 9);

  fill(235, 242, 255);
  text(connection, width - 230, 35);

  stroke(38, 52, 76);
  line(24, 76, width - 24, 76);
}

void drawRadar() {
  float px = 24;
  float py = 94;
  float pw = width * 0.62;
  float ph = height - 130;

  noStroke();
  fill(18, 28, 47);
  rect(px, py, pw, ph, 16);

  float cx = px + pw / 2;
  float cy = py + ph - 48;
  float r = min(pw * 0.43, ph * 0.68);

  stroke(35, 75, 92);
  strokeWeight(1);
  noFill();

  for (int i = 1; i <= 4; i++) {
    float rr = r * i / 4.0;
    arc(cx, cy, rr * 2, rr * 2, PI, TWO_PI);
  }

  line(cx - r, cy, cx + r, cy);
  line(cx, cy, cx, cy - r);
  line(cx, cy, cx - r * 0.707, cy - r * 0.707);
  line(cx, cy, cx + r * 0.707, cy - r * 0.707);

  fill(150, 170, 195);
  textFont(smallFont);
  textAlign(CENTER, CENTER);

  for (int i = 1; i <= 4; i++) {
    text(
      int(MAX_RANGE_CM * i / 4) + " cm",
      cx + 10,
      cy - r * i / 4.0 + 12
    );
  }

  text("0°", cx - r, cy + 15);
  text("90°", cx, cy - r - 10);
  text("180°", cx + r, cy + 15);

  textAlign(LEFT, BASELINE);

  // Angle mapping: 0° left, 90° up, 180° right.
  float theta = radians(scanAngle);

  float bx = cx + r * cos(PI - theta);
  float by = cy - r * sin(theta);

  stroke(35, 213, 255, 55);
  strokeWeight(10);
  line(cx, cy, bx, by);

  stroke(57, 213, 255);
  strokeWeight(2);
  line(cx, cy, bx, by);

  // Show ultrasonic reading on the scan beam.
  if (rangeCm >= 0 && rangeCm <= MAX_RANGE_CM) {
    float ratio = constrain(
      rangeCm / MAX_RANGE_CM, 0, 1
    );

    float dx = cx + (bx - cx) * ratio;
    float dy = cy + (by - cy) * ratio;

    int c = threatColor(threat);

    noStroke();
    fill(c, 55);
    ellipse(dx, dy, 26, 26);

    fill(c);
    ellipse(dx, dy, 10, 10);
  }

  noStroke();
  fill(57, 213, 255);
  ellipse(cx, cy, 11, 11);

  fill(235, 242, 255);
  textFont(normalFont);
  text("LIVE SCAN", px + 18, py + 27);
}

void drawStatusPanel() {
  float x = width * 0.66;
  float y = 94;
  float w = width - x - 24;
  float h = height - 130;

  noStroke();
  fill(18, 28, 47);
  rect(x, y, w, h, 16);

  float tx = x + 20;
  float yy = y + 32;

  fill(145, 163, 190);
  textFont(smallFont);
  text("DETECTED OBJECT", tx, yy);

  yy += 27;

  fill(235, 242, 255);
  textFont(normalFont);
  text(shortLabel(objectName, 24), tx, yy);

  yy += 34;

  fill(145, 163, 190);
  textFont(smallFont);
  text("AI CONFIDENCE", tx, yy);

  yy += 15;

  fill(38, 52, 76);
  rect(tx, yy, max(10, w - 40), 8, 4);

  fill(57, 213, 255);
  rect(tx, yy, max(10, w - 40) * confidence, 8, 4);

  yy += 28;

  fill(235, 242, 255);
  text(nf(confidence * 100, 0, 1) + "%", tx, yy);

  yy += 35;

  fill(145, 163, 190);
  text("HC-SR04 RANGE", tx, yy);

  yy += 24;

  fill(235, 242, 255);
  textFont(titleFont);

  String rangeText = rangeCm >= 0
    ? nf(rangeCm, 0, 1) + " cm"
    : "Unknown";

  text(rangeText, tx, yy);

  yy += 39;

  fill(145, 163, 190);
  textFont(smallFont);
  text("THREAT LEVEL", tx, yy);

  yy += 25;

  fill(threatColor(threat));
  rect(tx, yy - 17, min(150, w - 40), 28, 7);

  fill(9, 15, 28);
  textFont(normalFont);
  text(threat, tx + 10, yy + 2);

  yy += 44;

  fill(145, 163, 190);
  textFont(smallFont);
  text("SERVO ANGLE", tx, yy);

  yy += 22;

  fill(235, 242, 255);
  textFont(normalFont);
  text(nf(scanAngle, 0, 0) + "°", tx, yy);

  yy += 32;

  fill(145, 163, 190);
  textFont(smallFont);
  text("PACKETS RECEIVED: " + packets, tx, yy);

  yy += 23;

  text("LAST UPDATE: " + lastUpdated, tx, yy);

  if (lastPacketAt >= 0 &&
      millis() - lastPacketAt > 3000) {
    fill(255, 190, 70);
    text("DATA STALE", tx, y + h - 18);
  }
}

void drawFooter() {
  fill(145, 163, 190);
  textFont(smallFont);
  textAlign(LEFT, BASELINE);

  text(
    "TCP " + PORT + " | Invalid packets: " + badPackets,
    26, height - 12
  );

  textAlign(RIGHT, BASELINE);

  text(
    "Sensor range is not camera-derived distance",
    width - 26, height - 12
  );

  textAlign(LEFT, BASELINE);
}

int threatColor(String value) {
  if (value == null) {
    return color(150, 163, 185);
  }

  String v = value.toUpperCase(Locale.US);

  if (v.equals("HIGH")) {
    return color(255, 80, 105);
  }

  if (v.equals("MEDIUM")) {
    return color(255, 190, 70);
  }

  if (v.equals("LOW")) {
    return color(65, 210, 145);
  }

  return color(150, 163, 185);
}

String shortLabel(String s, int limit) {
  if (s == null) return "";

  if (s.length() <= limit) {
    return s;
  }

  return s.substring(0, limit - 3) + "...";
}

void exit() {
  try {
    if (client != null) client.stop();
  } catch (Exception ignored) {}

  try {
    if (server != null) server.stop();
  } catch (Exception ignored) {}

  super.exit();
}
