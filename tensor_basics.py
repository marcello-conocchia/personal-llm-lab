import torch


x = torch.tensor([2.0,3.0])
w = torch.tensor([6.0,1.0], requires_grad=True)

b = 1
zielwert = 10
ergebnis = x @ w + b
loss = (ergebnis - zielwert) **2
loss.backward()
print(loss)

torch.no_grad()
