
import processing.net.*;

Server dashboardServer;
Client aiClient;

int scanAngle = 90;
float distanceCm = -1;
float aiConfidence = 0;

String alertLevel = "UNKNOWN";
String aiLabel = "NONE";

int lastDataTime = 0;

color bg = color(8, 15, 29);
color panel = color(16, 28, 46);
color cyan = color(45, 220, 235);
color white = color(230, 240, 250);
color muted = color(130, 153, 178);
color green = color(55, 220, 145);
color amber = color(255, 190, 65);
color red = color(255, 80, 100);

PFont regularFont;
PFont boldFont;

void setup() {
  size(1250, 800);
  smooth(4);

  surface.setTitle("AI Radar Command Center");

  regularFont = createFont("Arial", 14);
  boldFont = createFont("Arial Bold", 18);

  dashboardServer = new Server(this, 5005);

  println("AI Radar Dashboard started.");
  println("Waiting for Python on port 5005...");
}

void draw() {
  readDashboardData();

  background(bg);

  drawHeader();
  drawRadar();
  drawCards();
  drawFooter();
}

// Receive comma-separated messages from Python:
// angle,distance,alert,label,confidence

void readDashboardData() {
  Client incoming = dashboardServer.available();

  if (incoming != null) {
    aiClient = incoming;
  }

  if (aiClient == null) return;

  while (aiClient.available() > 0) {
    String packet = aiClient.readStringUntil('\n');

    if (packet == null) return;

    String[] fields = split(trim(packet), ',');

    if (fields.length != 5) continue;

    try {
      int newAngle = int(fields[0]);
      float newDistance = float(fields[1]);
      String newAlert = fields[2];
      String newLabel = fields[3];
      float newConfidence = float(fields[4]);

      if (newAngle < 0 || newAngle > 180) continue;

      scanAngle = newAngle;
      distanceCm = newDistance;
      alertLevel = newAlert;
      aiLabel = newLabel;
      aiConfidence = newConfidence;
      lastDataTime = millis();
    }
    catch (Exception e) {
      println("Invalid data received.");
    }
  }
}

boolean connected() {
  return lastDataTime > 0 &&
         millis() - lastDataTime < 3000;
}

color alertColor() {
  if (alertLevel.equals("HIGH")) return red;
  if (alertLevel.equals("MEDIUM")) return amber;
  if (alertLevel.equals("LOW")) return green;
  return muted;
}

void drawHeader() {
  noStroke();
  fill(panel);
  rect(0, 0, width, 80);

  fill(cyan);
  rect(0, 78, width, 2);

  fill(cyan);
  textFont(boldFont);
  textSize(24);
  textAlign(LEFT, CENTER);
  text("AI RADAR", 25, 29);

  fill(white);
  textSize(14);
  text("COMMAND CENTER", 25, 55);

  fill(connected() ? green : red);
  circle(width - 205, 30, 10);

  fill(white);
  textFont(regularFont);
  textSize(13);
  text(connected() ? "SYSTEM ONLINE" : "WAITING FOR PYTHON",
       width - 190, 30);

  fill(muted);
  textAlign(RIGHT, CENTER);
  text("ARDUINO UNO  |  COM7  |  9600 BAUD",
       width - 25, 55);
}

void drawRadar() {
  float cx = 390;
  float cy = 680;
  float radius = 325;

  drawPanel(20, 100, 740, 650);

  fill(white);
  textFont(boldFont);
  textSize(17);
  textAlign(LEFT, CENTER);
  text("LIVE RADAR SCAN", 42, 130);

  fill(muted);
  textFont(regularFont);
  textSize(12);
  text("MAX RANGE: 40 CM", 42, 154);

  noStroke();
  fill(color(8, 24, 38));
  ellipse(cx, cy, radius * 2, radius * 2);

  pushMatrix();
  translate(cx, cy);

  noFill();
  strokeWeight(1);

  for (int r = 1; r <= 4; r++) {
    float d = radius * r / 2.0;
    stroke(color(38, 86, 108));
    arc(0, 0, d, d, PI, TWO_PI);
  }

  for (int a = 0; a <= 180; a += 30) {
    stroke(color(38, 86, 108));
    line(0, 0,
      radius * cos(radians(a)),
      -radius * sin(radians(a)));
  }

  stroke(color(38, 86, 108));
  line(-radius, 0, radius, 0);

  // Radar sweep
  stroke(color(45, 220, 235, 90));
  strokeWeight(3);
  line(0, 0,
    radius * cos(radians(scanAngle)),
    -radius * sin(radians(scanAngle)));

  // Target location estimated from distance and angle
  if (connected() &&
      distanceCm >= 0 &&
      distanceCm <= 40) {

    float r = map(distanceCm, 0, 40, 0, radius);
    float tx = r * cos(radians(scanAngle));
    float ty = -r * sin(radians(scanAngle));

    noStroke();
    fill(red);
    circle(tx, ty, 12);

    fill(white);
    textFont(regularFont);
    textSize(11);
    textAlign(LEFT, CENTER);
    text(nf(distanceCm, 0, 1) + " cm",
         tx + 10, ty);
  }

  noStroke();
  fill(cyan);
  circle(0, 0, 7);

  popMatrix();

  // Angle labels
  fill(muted);
  textFont(regularFont);
  textSize(11);
  textAlign(CENTER, CENTER);

  for (int a = 0; a <= 180; a += 30) {
    float r = radius + 17;
    text(a + "°",
      cx + r * cos(radians(a)),
      cy - r * sin(radians(a)));
  }
}

void drawCards() {
  int x = 785;
  int w = 440;

  drawPanel(x, 100, w, 145);
  drawLabel("SCAN ANGLE", x + 22, 130);

  fill(cyan);
  textFont(boldFont);
  textSize(38);
  textAlign(LEFT, CENTER);
  text(scanAngle + "°", x + 22, 188);

  fill(muted);
  textFont(regularFont);
  textSize(12);
  text("CURRENT SERVO POSITION", x + 145, 188);

  drawPanel(x, 260, w, 145);
  drawLabel("MEASURED DISTANCE", x + 22, 290);

  fill(white);
  textFont(boldFont);
  textSize(36);
  textAlign(LEFT, CENTER);
  text(distanceCm >= 0 ?
       nf(distanceCm, 0, 1) + " cm" : "-- cm",
       x + 22, 350);

  drawPanel(x, 420, w, 115);
  drawLabel("THREE-LEVEL ALERT", x + 22, 450);

  fill(alertColor());
  circle(x + 29, 486, 11);

  fill(alertColor());
  textFont(boldFont);
  textSize(19);
  textAlign(LEFT, CENTER);
  text(alertLevel, x + 48, 486);

  drawPanel(x, 550, w, 145);
  drawLabel("AI OBJECT CLASSIFICATION", x + 22, 580);

  fill(cyan);
  textFont(boldFont);
  textSize(19);
  textAlign(LEFT, CENTER);
  text("Object: " + aiLabel, x + 22, 620);

  fill(muted);
  textFont(regularFont);
  textSize(14);
  text("Confidence: " +
       nf(aiConfidence * 100, 0, 1) + "%",
       x + 22, 652);

  fill(muted);
  textSize(11);
  text("AI classification requires Python webcam inference.",
       x + 22, 675);
}

void drawPanel(float x, float y, float w, float h) {
  noStroke();
  fill(panel);
  rect(x, y, w, h, 12);

  stroke(color(40, 65, 87));
  strokeWeight(1);
  noFill();
  rect(x, y, w, h, 12);
}

void drawLabel(String label, float x, float y) {
  fill(muted);
  textFont(regularFont);
  textSize(12);
  textAlign(LEFT, CENTER);
  text(label, x, y);
}

void drawFooter() {
  fill(panel);
  noStroke();
  rect(0, 770, width, 30);

  fill(muted);
  textFont(regularFont);
  textSize(11);
  textAlign(LEFT, CENTER);
  text("AI-ENHANCED ULTRASONIC RADAR",
       25, 785);

  textAlign(RIGHT, CENTER);
  text(connected() ? "RECEIVING LIVE DATA" :
       "WAITING FOR CONNECTION",
       width - 25, 785);
}
