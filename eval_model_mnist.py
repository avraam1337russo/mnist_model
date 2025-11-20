import os.path
import sys

import torchvision.datasets
from PIL import Image
from mnist_tst import MnistModel
import torch
import torchvision.transforms as transform


def main():

    model = MnistModel()
    model.load_state_dict(torch.load('mnist_model.pth', weights_only=True))
    model.eval()
    image_transform = transform.Compose([transform.Grayscale(num_output_channels=1),
                                         transform.Resize((28, 28)),
                                         transform.ToTensor(),
                                         transform.Normalize((0.1307,),
                                                             (0.3081,))])
    dataset_ = torchvision.datasets.MNIST('../datasets/mnist', train=False, transform=image_transform, download=True)
    dataloader_ = torch.utils.data.DataLoader(dataset=dataset_, batch_size=1, shuffle=True)
    iter_ = iter(dataloader_)
    img, label = next(iter_)
    # img = Image.open(img)
    # image_tensor = image_transform(img).unsqueeze(0)
    make_prediction(model, img, label)



def make_prediction(model, image_tensor, label):
    with torch.no_grad():
        output = model(image_tensor)
        prediction = torch.argmax(output, dim=1).item()
        # probability = torch.exp(output[0, prediction]).item()
        print(f'Истинная цифра: {label.item()}')
        print(f'Предсказанная цифра: {prediction}')
        print(f'Логарифмы вероятностей: {output.numpy()}')

        # Получение обычных вероятностей
        probabilities = torch.exp(output).numpy()
        print(f'Вероятности: {probabilities}')


if __name__ == '__main__':
    main()
