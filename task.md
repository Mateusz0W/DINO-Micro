Odnośnie notebooka z finetuningiem dostałem taki feedback:

```
- there is some starting code for training with sifnet
- the cosine similarities between bare and finetuned model do not look promising
To do:
- understand the examplary code you use
- Check the parameters of finetuning - probably you are overtraining it - check the training graphs with the test set and check other metrics than loss during training 
- Also think how to implement metric learning for this model 
```

Faktycznie po dostrojeniu spada średnie podobieństwo embeddingów pomiędzy różnymi klasami, ale pomiędzy próbkami tej samej klasy rozkład podobieństw robi się bardzo prawoskośny, więc ciężko uznać pierwszy run za sukces. 

Napisz w scripts/ skrypt, który nauczy modele z poprawionymi hiperparametrami dla lepszej generalizacji. W skrypcie uwzględnij podział na dane treningowe i testowe, na razie w splicie 80/20. 

Naucz cztery modele:
1. taki sam jak w notebooku finetune_dinov2, z zapisywaniem dodatkowych metryk
2. nauczony na niezmienionym zbiorze, ale z poprawionymi hiperparametrami uczenia względem tych, które są w notebooku z finetuningiem, dla lepszej generalizacji
3. nauczony z oryginalnymi hiperparametrami, ale na zbalansowanych danych (w tym celu musisz zaimplementować równoważenie zbioru, niech liczebność każdej z klas będzie zrównana do liczebności najmniejszej klasy w siftnet)
4. nauczony zarówno z poprawionymi hipermarametrami, jak i na zbalansowanym zbiorze

Niech logi z uczenia (epoki i zmieniające się metryki) zapisywane będą do plików csv w folderze outputs/. Modele powinny być zapisywane w formacie pth, też w outputs/. Dopisz również dodatkowy notebook, który na podstawie otrzymanych modeli i logów wykona porównanie powyższych modeli oraz modelu bazowego, bez dostrajania (analogicznie do notebooka finetune_dinov2, z porównaniem podobieństw i analizą PCA/TSNE). Analizę wykonaj na podstawie zbioru testowego, wspólnego dla wszystkich modeli.