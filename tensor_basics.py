import torch


x = torch.tensor([2.0,3.0])

w = torch.tensor([6.0,1.0], requires_grad=True)
zielwert = 10
b = 1
for i in range (100):
 print("Aktueller Schleifendurchgang: " , i)
 ergebnis = x @ w + b
 print("Aktuelles Ergebnis: " , ergebnis)
 loss = (ergebnis - zielwert) **2
 loss.backward()
 print("Aktueller Loss: " , loss)
 if ergebnis == zielwert:
  print(ergebnis)
  break


 with torch.no_grad():
    w -= 0.01 * w.grad

 w.grad.zero_()
 print(w)
