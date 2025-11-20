import torch
import torchvision.datasets
import torchvision.transforms as tfs


class MnistModel(torch.nn.Module):
    def __init__(self):
        super(MnistModel, self).__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, 3, 1, 0)
        self.conv2 = torch.nn.Conv2d(32, 64, 3, 1, 0)
        self.dropout1 = torch.nn.Dropout(0.25)
        self.dropout2 = torch.nn.Dropout(0.5)
        self.fc1 = torch.nn.Linear(9216, 128)
        self.fc2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        out = self.conv1(x)
        out = torch.nn.functional.relu(out)
        out = self.conv2(out)
        out = torch.nn.functional.relu(out)
        out = torch.nn.functional.max_pool2d(out, kernel_size=2, stride=2)
        out = self.dropout1(out)
        out = torch.flatten(out, 1)
        out = self.fc1(out)
        out = torch.nn.functional.relu(out)
        out = self.dropout2(out)
        out = self.fc2(out)
        output = torch.log_softmax(out, dim=1)
        return output


def train(model, device, train_dataloader, epoch, optimizer, log_interval):
    model.train()

    for batch_index, (data_, target_) in enumerate(train_dataloader):
        data_, target_ = data_.to(device), target_.to(device)
        output = model(data_)
        loss = torch.nn.functional.nll_loss(output, target_)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if batch_index % log_interval == 0:
            print \
                (f'Train epoch: {epoch}, Images were handled: {batch_index * len(data_)} / {len(train_dataloader.dataset)},'
                 f'% in the current epoch: {100. * batch_index / len(train_dataloader)}, loss: {loss.item()}')


def test(model, device, test_dataloader):
    model.eval()
    sum_correct = 0
    sum_loss = 0

    with torch.no_grad():
        for data_, target_ in test_dataloader:
            data_, target_ = data_.to(device), target_.to(device)
            output = model(data_)
            prediction = torch.argmax(output, dim=1, keepdim=True)
            sum_correct += prediction.eq(target_.view_as(prediction)).sum().item()
            sum_loss += torch.nn.functional.nll_loss(output, target_, reduction='sum').item()

        sum_loss = sum_loss / len(test_dataloader.dataset)
        print \
            (f'Average loss: {sum_loss:.4f}, Accuracy: {sum_correct} / {len(test_dataloader.dataset)}, %: {100. * sum_correct / len(test_dataloader.dataset)}')


def main():
    num_epochs = 14
    log_interval = 10
    batch_size = 64
    test_batch_size = 1000
    lr = 1.0

    image_transform = tfs.Compose([tfs.ToTensor(), tfs.Normalize((0.1307,), (0.3081,))])
    train_dataset = torchvision.datasets.MNIST('../datasets/_mnist_', train=True, transform=image_transform,
                                               download=True)
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_dataset = torchvision.datasets.MNIST('../datasets/_mnist_', train=False, transform=image_transform)
    test_dataloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=test_batch_size, shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MnistModel().to(device)
    optimizer = torch.optim.Adadelta(params=model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=1, gamma=0.7)

    for epoch_ in range(1, num_epochs + 1):
        train(model, device, train_dataloader, epoch_, optimizer, log_interval)
        test(model, device, test_dataloader)
        scheduler.step()
    model_st = model.state_dict()
    torch.save(model_st, 'mnist_model.pth')


if __name__ == '__main__':
    main()
