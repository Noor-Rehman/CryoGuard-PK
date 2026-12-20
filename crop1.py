from PIL import Image
im = Image.open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\_w_ovfix.png')
print('size', im.size)
# Analytics Overview panel region (approx x 220..565, y 435..570)
crop = im.crop((220, 435, 565, 572)).resize((690, 274), Image.LANCZOS)
crop.save(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\_c_analytics.png')
# Risk overview donut region
crop2 = im.crop((955, 140, 1280, 435))
crop2.save(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\_c_risk.png')
print('saved')
