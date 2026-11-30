# ML – Formelsammlung

## 1. Skalarprodukt

$$
x \cdot w = x_1 \cdot w_1 + x_2 \cdot w_2
$$

- x: Eingabevektor
- w: Gewichtsvektor
- x₁, x₂: einzelne Eingabewerte
- w₁, w₂: einzelne Gewichte

Zweck: Werte an derselben Position multiplizieren und die Ergebnisse addieren.

PyTorch: `x @ w`

## 2. Forward Pass

$$
\hat{y} = x \cdot w + b
$$

- ŷ: Vorhersage
- x: Eingabedaten
- w: Gewichte
- b: Bias

Zweck: Vorhersage des Modells berechnen.

PyTorch: `ergebnis = x @ w + b`

## 3. Quadratischer Fehler (Loss)

$$
L = (\hat{y} - y)^2
$$

- L: Loss (Fehler)
- ŷ: Vorhersage
- y: Zielwert

Zweck: Abweichung zwischen Vorhersage und Zielwert messen. Größere Abweichungen werden stärker bestraft.

PyTorch: `loss = (ergebnis - zielwert)**2`

## 4. Gradientenberechnung

$$
g_i = 2 \cdot (\hat{y}-y) \cdot x_i
$$

- gᵢ: Gradient des jeweiligen Gewichts
- ŷ: Vorhersage
- y: Zielwert
- xᵢ: zugehöriger Eingabewert
- 2: Faktor aus der Ableitung des quadratischen Fehlers

Zweck: Bestimmen, wie empfindlich der Loss auf eine kleine Gewichtsänderung reagiert. Diese Formel gilt für unser lineares Modell mit quadratischem Fehler.

PyTorch: `loss.backward()` und `w.grad`

## 5. Gradientenabstieg

$$
w_{neu} = w_{alt} - \eta \cdot g
$$

- w_neu: neue Gewichte
- w_alt: bisherige Gewichte
- η: Lernrate (Eta)
- g: Gradient

Zweck: Gewichte anpassen, um den Loss zu minimieren.

PyTorch: `w -= learning_rate * w.grad` innerhalb von `torch.no_grad()`.

## Trainingsablauf

1. Vorhersage berechnen
2. Loss berechnen
3. Gradienten berechnen
4. Gewichte aktualisieren
5. Gradienten zurücksetzen (`w.grad.zero_()`)
6. Wiederholen