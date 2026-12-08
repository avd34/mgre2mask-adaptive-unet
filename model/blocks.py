import torch
import torch.nn as nn
import torch.nn.functional as F


class DownConvBlock(nn.Module):
    def __init__(self, 
                 in_channels, 
                 out_channels, 
                 kernel_size    = 3, 
                 stride         = 1, 
                 padding        = 1, 
                 pool_size      = 2, 
                 activation     = 'sigmoid', 
                 dropout_rate   = 0.0, 
                 doubleConv     = False
                 ):
        
        super(DownConvBlock, self).__init__()
                
        # Define the Conv3d layer
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        if doubleConv:
            self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        # Define batch normalization
        self.batch_norm = nn.BatchNorm3d(out_channels)
        # Define the activation type
        if activation == 'relu':
            self.activ= nn.ReLU()
        elif activation == 'sigmoid':
            self.activ = nn.Sigmoid()
        elif activation == 'tanh':
            self.activ = nn.Tanh()
        elif activation == 'silu':
            self.activ = nn.SiLU()
        elif activation == 'elu':
            self.activ = nn.ELU()

        # Define max pooling
        self.max_pool = nn.MaxPool3d(kernel_size=pool_size, stride=pool_size, padding=0)    
        # Define dropout
        self.dropout = nn.Dropout3d(p=dropout_rate)
        # Store doubleConv status
        self.doubleConv = doubleConv
        
    def forward(self, x):
        
        # Apply convolution
        x = self.conv(x)
        # Apply batch normalization
        x = self.batch_norm(x)
        # Apply the activation function
        activ = self.activ(x)

        if self.doubleConv:
            # Apply convolution
            x = self.conv2(activ)
            # Apply batch normalization
            x = self.batch_norm(x)
            # Apply the activation function
            activ = self.activ(x)
            
        # Apply dropout
        x = self.dropout(activ)               
        # Apply max pooling
        x = self.max_pool(x)
        
        # Return both outputs: pooled result, and activation result for skip connections
        return x, activ
    
class FMNetworkELU(nn.Module):
    """
    THis class defines the FMN network, a fully-connected feed-forward network that receives a certain side information
    tensor as input. The output of the network are the weights for the 3d convolution operation. ELU activation is used.
    """

    def __init__(self, initial_size, size_weights):
        super(FMNetworkELU, self).__init__()
        self.initial_size = initial_size
        self.size_weights = size_weights

        def layer(in_features, out_features):
            linear_layer = [nn.Linear(in_features=in_features, out_features=out_features, bias=True),
                            nn.ELU()]
            return linear_layer

        self.layers = nn.Sequential(
            *layer(in_features=6, out_features=self.initial_size),
            *layer(in_features=self.initial_size, out_features=self.initial_size * 4),
            *layer(in_features=self.initial_size * 4, out_features=self.initial_size * 16),
            *layer(in_features=initial_size * 16, out_features=self.size_weights)
        )

    def forward(self, input):
        weights = self.layers(input)

        return weights

class AdaptiveConv(nn.Module):
    """
    Adaptive convolution operation using the FMN network for each sample in the batch.
    """
    def __init__(self, 
                 in_channel, 
                 out_channel, 
                 kernel_size, 
                 stride         = (1,1,1), 
                 padding        = (0,1,1), 
                 activation     = 'elu'
                 ):
        
        super(AdaptiveConv, self).__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.size_FMN = int(in_channel * out_channel * self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2])
        self.FMN = FMNetworkELU(12, self.size_FMN)
        self.BN = nn.BatchNorm3d(out_channel)

        if activation == 'relu':
            self.activ = nn.ReLU()
        elif activation == 'sigmoid':
            self.activ = nn.Sigmoid()
        elif activation == 'tanh':
            self.activ = nn.Tanh()
        elif activation == 'silu':
            self.activ = nn.SiLU()
        elif activation == 'elu':
            self.activ = nn.ELU()

    def forward(self, x, side_information):
        batch_size = x.shape[0]
        outputs = []

        for i in range(batch_size):
            # Compute convolution weights for the current sample
            #print("DEBUG side_information[i].shape:", side_information[i].shape)

            conv_weight = self.FMN(side_information[i]).reshape(
                self.out_channel, self.in_channel, self.kernel_size[0], self.kernel_size[1], self.kernel_size[2]
            )

            # Perform convolution for the current sample
            out = F.conv3d(
                x[i].unsqueeze(0), conv_weight, bias=None, stride=self.stride, padding=self.padding
            )

            # Apply batch normalization and activation
            out = self.BN(out)
            out = self.activ(out)

            outputs.append(out)

        # Concatenate outputs to form the batch
        return torch.cat(outputs, dim=0)
    
class AdaptiveConvBlock(nn.Module):
    """
    Class for performing double convolution with ELU activation.
    One Adaptive convolution and one conventional convolution.
    """                
    def __init__(self, in_channel, out_channel, kernel_size = (3, 3, 3), stride = (1,1,1), padding = 1, pool_size = 2, activation='elu', dropout_rate=0.0, doubleConv=False):
        super(AdaptiveConvBlock, self).__init__()
        self.EncodingConv1 = AdaptiveConv(in_channel, out_channel, kernel_size, stride=(1,1,1), padding=(0,1,1), activation = activation)
        if doubleConv:
            self.EncodingConv2 = nn.Conv3d(out_channel, out_channel, kernel_size=kernel_size,
                                           stride=stride, padding=padding, bias=False)
        self.BN = nn.BatchNorm3d(out_channel)
        # Define dropout
        self.dropout = nn.Dropout3d(p=dropout_rate)

        if activation == 'relu':
            self.activ = nn.ReLU()
        elif activation == 'sigmoid':
            self.activ = nn.Sigmoid()
        elif activation == 'tanh':
            self.activ = nn.Tanh()
        elif activation == 'silu':
            self.activ = nn.SiLU()
        elif activation == 'elu':
            self.activ = nn.ELU()

        self.doubleConv = doubleConv
        self.max_pool = nn.MaxPool3d(kernel_size=pool_size, stride=pool_size, padding=0)

    def forward(self, x, side_information):
        # Adaptive convolution with side information (TE_vector)
        x = self.EncodingConv1(x, side_information)
        
        if self.doubleConv:
            x = self.EncodingConv2(x)
            x = self.BN(x)
            x = self.activ(x)
        
        # Apply dropout
        x = self.dropout(x) 
        # Return pooled output and skip connection
        x_pooled = self.max_pool(x)
        return x_pooled, x

class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 3, 3), stride=1, padding=1, pool_size=2, activation='sigmoid', dropout_rate=0.0, upsample_size=(2, 2, 2), doubleConv=False):
        super(BottleneckBlock, self).__init__()
              
        # Define the 3D convolutional layer
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        if doubleConv:
            self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        
        # Define batch normalization
        self.batch_norm = nn.BatchNorm3d(out_channels)

        # Define dropout
        self.dropout = nn.Dropout3d(p=dropout_rate)
        
        # Define upsampling layer
        self.upsample = nn.Upsample(scale_factor=upsample_size, mode='trilinear', align_corners=True)

        # Define the activation type
        if activation == 'relu':
            self.activ= nn.ReLU()
        elif activation == 'sigmoid':
            self.activ = nn.Sigmoid()
        elif activation == 'tanh':
            self.activ = nn.Tanh()
        elif activation == 'silu':
            self.activ = nn.SiLU()
        elif activation == 'elu':
            self.activ = nn.ELU()

        self.doubleConv = doubleConv


    def forward(self, x):
        #print("DEBUG bottleneck entry x.shape:", x.shape)
        # Apply convolution
        x = self.conv(x)
        # Apply batch normalization
        bn_output = self.batch_norm(x)
        # Apply the activation function
        activ = self.activ(bn_output)

        if self.doubleConv:
            # Apply convolution
            x = self.conv2(activ)
            # Apply batch normalization
            x = self.batch_norm(x)
            # Apply the activation function
            x = self.activ(x)


        # Apply dropout
        x = self.dropout(x)           
        # Apply upsampling
        #x = self.upsample(x)
        
        return x
    
class UpConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 3, 3), stride=1, padding=1, pool_size=2, activation='sigmoid', dropout_rate=0.0, upsample_size=(2, 2, 2), doubleConv=False):
        super(UpConvBlock, self).__init__()

        # Define the Conv2dTranspose layer for upsampling
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)

        # Define the Conv3d layer for processing after concatenation
        self.conv = nn.Conv3d(out_channels*2, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        if doubleConv:
            self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        
        # Define batch normalization
        self.batch_norm = nn.BatchNorm3d(out_channels)

        # Define dropout
        self.dropout = nn.Dropout3d(p=dropout_rate)

        # Define additional upsampling (if needed)
        self.upsample = nn.Upsample(scale_factor=upsample_size, mode='trilinear', align_corners=True)

        # Store the activation type
        if activation == 'relu':
            self.activ= nn.ReLU()
        elif activation == 'sigmoid':
            self.activ = nn.Sigmoid()
        elif activation == 'tanh':
            self.activ = nn.Tanh()
        elif activation == 'silu':
            self.activ = nn.SiLU()
        elif activation == 'elu':
            self.activ = nn.ELU()
        
        self.doubleConv = doubleConv


    def forward(self, x, skip_connection):
        # Apply Conv2dTranspose for upsampling
        x = self.conv_transpose(x)
        #print ("DEBUG x.shape:", x.shape)
        #print ("DEBUG skip_connection.shape:", skip_connection.shape)
        

        # Concatenate with the skip connection along the channel dimension (dim=1)
        x = torch.cat([x, skip_connection], dim=1)

        # Apply the Conv2d layer
        x = self.conv(x)
        # Apply batch normalization
        x = self.batch_norm(x)
        x = self.activ(x)

        if self.doubleConv:
            # Apply convolution
            x = self.conv2(x)
            # Apply batch normalization
            x = self.batch_norm(x)
            # Apply the activation function
            x = self.activ(x)

        # Apply dropout
        x = self.dropout(x)

        # Apply upsampling (optional, may not be needed if using Conv2dTranspose)
        x = self.upsample(x)

        return x
