#Building docker image for CCN -Pytorch bases falsk application 
#using best practices and running on nvidia gpu based runtime

#commands for creating docker images

docker build -t cnn/restnet-pytorch-cifar10 .
docker run --gpus all -it -p 5000:5000 cnn/restnet-pytorch-cifar10
