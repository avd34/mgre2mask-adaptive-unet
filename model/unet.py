import torch.nn as nn
from model.blocks import DownConvBlock, BottleneckBlock, UpConvBlock, AdaptiveConvBlock


# Define the U-Net model
class UNet(nn.Module):
    def __init__(self, input_channels   = 6, 
                 output_channels        = 3, 
                 filters                = [12, 24, 48, 96, 192], 
                 activation             = 'sigmoid', 
                 dropout_rate           = 0.0, 
                 doubleConv             = False, 
                 finalActivation        = 'linear', 
                 channels_to_activate   = None,
                 level_activations      = None,
                 level_dropout_rates    = None):
        
        super(UNet, self).__init__()

        # Defaults reproduce the original block settings. The older scalar
        # activation/dropout_rate arguments are retained for existing callers.
        default_activations = {
            'encoder': ('silu',) * 5,
            'bottleneck': 'silu',
            'decoder': ('relu',) * 5,
        }
        default_dropout_rates = {
            'encoder': (0.0, 0.1, 0.2, 0.25, 0.25),
            'bottleneck': 0.3,
            'decoder': (0.1, 0.1, 0.0, 0.0, 0.0),
        }
        level_activations = default_activations if level_activations is None else level_activations
        level_dropout_rates = default_dropout_rates if level_dropout_rates is None else level_dropout_rates

        for name, config in (('level_activations', level_activations),
                             ('level_dropout_rates', level_dropout_rates)):
            if not isinstance(config, dict) or set(config) != {'encoder', 'bottleneck', 'decoder'}:
                raise ValueError(f"{name} must contain encoder, bottleneck, and decoder")
            if len(config['encoder']) != 5 or len(config['decoder']) != 5:
                raise ValueError(f"{name} must have five encoder and five decoder values")

        valid_activations = {'relu', 'sigmoid', 'tanh', 'silu', 'elu'}
        for name in ('encoder', 'bottleneck', 'decoder'):
            values = level_activations[name] if name != 'bottleneck' else (level_activations[name],)
            if any(value not in valid_activations for value in values):
                raise ValueError(f"Unsupported activation in {name}: {values}")
            rates = level_dropout_rates[name] if name != 'bottleneck' else (level_dropout_rates[name],)
            if any(not isinstance(rate, (int, float)) or not 0 <= rate <= 1 for rate in rates):
                raise ValueError(f"Dropout rates in {name} must be between 0 and 1")

        self.level_activations = {
            'encoder': tuple(level_activations['encoder']),
            'bottleneck': level_activations['bottleneck'],
            'decoder': tuple(level_activations['decoder']),
        }
        self.level_dropout_rates = {
            'encoder': tuple(level_dropout_rates['encoder']),
            'bottleneck': level_dropout_rates['bottleneck'],
            'decoder': tuple(level_dropout_rates['decoder']),
        }

        # Down-sampling path
        self.encoders = nn.ModuleList()
        
        current_channels = input_channels
        out_ch = filters[0]
        block = AdaptiveConvBlock(
            in_channel    = current_channels,
            out_channel   = out_ch,
            kernel_size   = (1, 3, 3),
            stride        = (1, 1, 1),
            padding       = (0, 1, 1),
            pool_size     = (1, 2, 2),
            activation    = level_activations['encoder'][0],
            dropout_rate  = level_dropout_rates['encoder'][0],
            doubleConv    = doubleConv
        )
        self.encoders.append(block)
        
        current_channels = out_ch
        out_ch = filters[1]
        block = DownConvBlock(
            in_channels    = current_channels,
            out_channels   = out_ch,
            kernel_size   = (1, 3, 3),
            stride        = (1, 1, 1),
            padding       = (0, 1, 1),
            pool_size     = (1, 2, 2),
            activation    = level_activations['encoder'][1],
            dropout_rate  = level_dropout_rates['encoder'][1],
            doubleConv    = doubleConv
        )
        self.encoders.append(block)

        current_channels = out_ch
        out_ch = filters[2]
        block = DownConvBlock(
            in_channels    = current_channels,
            out_channels   = out_ch,
            kernel_size   = (1, 3, 3),
            stride        = (1, 1, 1),
            padding       = (0, 1, 1),
            pool_size     = (1, 2, 2),
            activation    = level_activations['encoder'][2],
            dropout_rate  = level_dropout_rates['encoder'][2],
            doubleConv    = doubleConv
        )
        self.encoders.append(block)

        current_channels = out_ch
        out_ch = filters[3]
        block = DownConvBlock(
            in_channels   = current_channels,
            out_channels  = out_ch,
            kernel_size   = (3, 3, 3),
            stride        = (1, 1, 1),
            padding       = (1, 1, 1),
            pool_size     = (2, 2, 2),
            activation    = level_activations['encoder'][3],
            dropout_rate  = level_dropout_rates['encoder'][3],
            doubleConv    = doubleConv
        )
        self.encoders.append(block)

        current_channels = out_ch
        out_ch = filters[4]
        block = DownConvBlock(
            in_channels   = current_channels,
            out_channels  = out_ch,
            kernel_size   = (3, 3, 3),
            stride        = (1, 1, 1),
            padding       = (1, 1, 1),
            pool_size     = (2, 2, 2),
            activation    = level_activations['encoder'][4],
            dropout_rate  = level_dropout_rates['encoder'][4],
            doubleConv    = doubleConv
        )
        self.encoders.append(block)
        
        # Bottleneck
        self.bottleneck = BottleneckBlock(in_channels   = filters[-1], 
                                          out_channels  = filters[-1] * 2, 
                                          kernel_size   = (3, 3, 3), 
                                          stride        = (1, 1, 1),
                                          padding       = (1, 1, 1),
                                          pool_size     = (2, 2, 2),
                                          activation    = level_activations['bottleneck'],
                                          dropout_rate  = level_dropout_rates['bottleneck'],
                                          upsample_size = (2, 2, 2),
                                          doubleConv    = doubleConv)

        # Up-sampling path
        self.up_convs = nn.ModuleList()
        up_channels = list(reversed(filters))
        depth_downsamples = 2

        self.up_convs.append(UpConvBlock(in_channels    = up_channels[0] * 2,
                                            out_channels    = up_channels[0],
                                            kernel_size     = (2, 2, 2),#(3, 3, 3), 
                                            stride          = (2, 2, 2), 
                                            padding         = (0, 0, 0), 
                                            pool_size       = (2, 2, 2), 
                                            activation      = level_activations['decoder'][0],
                                            dropout_rate    = level_dropout_rates['decoder'][0],
                                            upsample_size   = (2, 2, 2),
                                            doubleConv      = doubleConv
                                            )
            )

        self.up_convs.append(UpConvBlock(in_channels    = up_channels[1] * 2,
                                            out_channels    = up_channels[1],
                                            kernel_size     = (2, 2, 2),#(3, 3, 3), 
                                            stride          = (2, 2, 2), 
                                            padding         = (0, 0, 0), 
                                            pool_size       = (2, 2, 2), 
                                            activation      = level_activations['decoder'][1],
                                            dropout_rate    = level_dropout_rates['decoder'][1],
                                            upsample_size   = (2, 2, 2),
                                            doubleConv      = doubleConv
                                            )
            ) 

        self.up_convs.append(UpConvBlock(in_channels    = up_channels[2] * 2,
                                            out_channels    = up_channels[2],
                                            kernel_size     = (1, 2, 2),#(3, 3, 3), 
                                            stride          = (1, 2, 2), 
                                            padding         = (0, 0, 0), 
                                            pool_size       = (2, 2, 2), 
                                            activation      = level_activations['decoder'][2],
                                            dropout_rate    = level_dropout_rates['decoder'][2],
                                            upsample_size   = (1, 2, 2),
                                            doubleConv      = doubleConv
                                            )
            ) 

        self.up_convs.append(UpConvBlock(in_channels    = up_channels[3] * 2,
                                            out_channels    = up_channels[3],
                                            kernel_size     = (1, 2, 2),#(3, 3, 3), 
                                            stride          = (1, 2, 2), 
                                            padding         = (0, 0, 0), 
                                            pool_size       = (2, 2, 2), 
                                            activation      = level_activations['decoder'][3],
                                            dropout_rate    = level_dropout_rates['decoder'][3],
                                            upsample_size   = (1, 2, 2),
                                            doubleConv      = doubleConv
                                            )
            )

        self.up_convs.append(UpConvBlock(in_channels    = up_channels[4] * 2,
                                            out_channels    = up_channels[4],
                                            kernel_size     = (1, 2, 2),#(3, 3, 3), 
                                            stride          = (1, 2, 2), 
                                            padding         = (0, 0, 0), 
                                            pool_size       = (2, 2, 2), 
                                            activation      = level_activations['decoder'][4],
                                            dropout_rate    = level_dropout_rates['decoder'][4],
                                            upsample_size   = (1, 2, 2),
                                            doubleConv      = doubleConv
                                            )
            )
        

        # Final output layer
        self.final_conv = nn.Conv3d(in_channels=filters[0], out_channels=output_channels, kernel_size=1)

        if finalActivation == 'relu':
            self.finalActivation= nn.ReLU()
        elif finalActivation == 'linear':
            self.finalActivation = nn.Identity()

        # Channels to apply the final activation function
        self.channels_to_activate = channels_to_activate if channels_to_activate is not None else []
        self.model_config = {
            'input_channels': input_channels,
            'output_channels': output_channels,
            'filters': tuple(filters),
            'doubleConv': doubleConv,
            'finalActivation': finalActivation,
            'channels_to_activate': tuple(self.channels_to_activate),
            'level_activations': self.level_activations,
            'level_dropout_rates': self.level_dropout_rates,
        }

    def forward(self, x, TE_vector):
        # Store skip connections
        skip_connections = []
        
        # first_block = self.encoders[0]
        # x_pooled, x_skip = first_block(x)
        # skip_connections.append(x_skip)
        # x = x_pooled

        AdaptiveConv_block = self.encoders[0] # adaptive convolution
        #print(TE_vector.shape)
        x_pooled, x_skip = AdaptiveConv_block(x,TE_vector)
        skip_connections.append(x_skip)
        x = x_pooled
        #print(f"Shape after first AdaptiveConv: {x.shape}, Skip connection shape: {x_skip.shape}")

        # AdaptiveConv_block = self.encoders[1] # adaptive convolution
        # x_pooled, x_skip = AdaptiveConv_block(x,TE_vector)
        # skip_connections.append(x_skip)
        # x = x_pooled
        # #print(f"Shape after second AdaptiveConv: {x.shape}, Skip connection shape: {x_skip.shape}")
        
        # AdaptiveConv_block = self.encoders[2] # adaptive convolution
        # x_pooled, x_skip = AdaptiveConv_block(x,TE_vector)
        # skip_connections.append(x_skip)
        # x = x_pooled
        # #print(f"Shape after second AdaptiveConv: {x.shape}, Skip connection shape: {x_skip.shape}")

        # Further down-sampling path
        for encoder in self.encoders[1:]:
            x_pooled, x_skip = encoder(x)
            skip_connections.append(x_skip)
            x = x_pooled
            #print(f"downconv level {len(skip_connections)} - x shape: {x.shape}, Skip connection shape: {x_skip.shape}")

        # Bottleneck
        x = self.bottleneck(x)
        #print(f"Shape after bottleneck: {x.shape}")
        
        # Up-sampling path
        skip_connections = skip_connections[::-1]  # Reverse the order for up-sampling
        for i, up_conv in enumerate(self.up_convs):
            
            skip_connection = skip_connections[i]
            #print(f"upsample level {i+1} - Skip connection shape: {skip_connection.shape}, x shape: {x.shape}")
            x = up_conv(x, skip_connection)

        # Final output layer
        x = self.final_conv(x)
        # Apply the activation function to selected channels
        if self.channels_to_activate:
            x_clone = x.clone()
            x_clone[:, self.channels_to_activate, ...] = self.finalActivation(x[:, self.channels_to_activate, ...])
            #print(f"Final output shape with activation: {x_clone.shape}")
            return x_clone
        else:
            #print(f"Final output shape: {x.shape}")
            return x
        
        #return x
