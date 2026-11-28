import torch
import torch.utils.data as Data
from torchvision import datasets, transforms
from torchvision.datasets import FashionMNIST
from model import ResNet
def test_val_data():
    test_dataset = FashionMNIST(root='./data',
                                 train=False,
                                 download=True,
                                 transform=transforms.Compose([transforms.Resize(size=32),transforms.ToTensor()]))
    test_loader = Data.DataLoader(dataset=test_dataset,batch_size=1,shuffle=True,num_workers=0)
    return test_loader

def train_model(model,test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=model.to(device)

    test_correct=0.0
    test_num=0

    with torch.no_grad():#不算梯度
        for (b_x, b_y) in test_loader:
            b_x=b_x.to(device)
            b_y=b_y.to(device)
            model.eval()#评估模式

            output = model(b_x)  # 模型

            pre_lab = torch.argmax(output, dim=1)  # Softmax最大结果
            label=b_y.item()
            result=pre_lab.item()
            test_correct += torch.sum(pre_lab==b_y.data)
            test_num+=b_x.size(0)
            print(f"label:{FashionMNIST.classes[label]},result:{FashionMNIST.classes[result]},right?{label==result}")
    test_acc = test_correct / test_num
    print("测试准确率",test_acc)

if __name__ == '__main__':
    model = ResNet()
    model.load_state_dict(torch.load('best_model.pth'))
    test_loader = test_val_data()
    train_model(model,test_loader)