Below details each network class, where it is implemented, and its main layers.

2.1 Overview of Implementations

![image](https://github.com/user-attachments/assets/9aea9697-e585-4162-b608-9a5b726b6f5c)

2.2 Vanilla MLP: DrugsCombModel (in model.py)

`class DrugsCombModel():`
    `def __init__(self, drug_a_features_len, drug_b_features_len, cl_features_len):`
        `# input_len = drugA_dim + drugB_dim + cell_line_dim (all three = 2401)`
        `self.input_len = int(drug_a_features_len) \`
                       `+ int(drug_b_features_len) \`
                       `+ int(cl_features_len)  `
        `# Actually in TransSynergy, input = 4 channels of 2401 each + 4 metadata dims = 9608`

    def __mlp_model(self, nodes_nums, input_len):
        """
        Builds a feed-forward MLP:
        - Dense → BatchNorm → ReLU → Dropout, repeated for each hidden layer
        - Final Dense(1) for regression output
        nodes_nums example: [9608, 2048, 1024, 256]
        """
        inp = tf.keras.Input(shape=(input_len,))
        x = inp
        for i in range(1, len(nodes_nums)):
            x = Dense(nodes_nums[i],
                      kernel_initializer='glorot_uniform',
                      kernel_regularizer=tf.keras.regularizers.l2(1e-5))(x)
            x = BatchNormalization()(x)
            x = Activation('relu')(x)
            x = Dropout(setting.dropout)(x)
        out = Dense(1)(x)  # Scalar output
        return tf.keras.Model(inputs=inp, outputs=out)

    def compile_transfer_learning_model(self, model):
        """
        Uses Adam(lr=setting.start_lr, decay=setting.lr_decay),
        loss = custom MSE + Pearson penalty, metrics=['mse', correlation].
        """
        cust_opt = Adam(lr=setting.start_lr, decay=setting.lr_decay)
        model.compile(
            optimizer=cust_opt,
            loss=DrugsCombModel.get_loss(),
            metrics=['mse', DrugsCombModel.correlation_coefficient_loss]
        )
        return model

    def get_model(self, method=setting.model_type):
        """
        If method=="mlp", calls self.__mlp_model(FC_layout, input_len).
        If method=="cnn" or "attention", dynamically calls __cnn_model or __attention_model.
        Returns a compiled Keras model.
        """
        model_fn = getattr(self,
                           f"_{self.__class__.__name__}__{method}_model",
                           self.__mlp_model)
        keras_model = model_fn(setting.FC_layout, self.input_len)
        return self.compile_transfer_learning_model(keras_model)


* Input dimension: Must match the preprocessed feature length (9608).

* Hidden layers: Sizes defined in setting.FC_layout.

* Dropout: Controlled by setting.dropout.

* Loss/metrics: Custom MSE + correlation penalty.

2.3 Attention-Enhanced Network: TransSynergyAttnNet (in `attention_model.py`)

class AttentionBlock(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.query = nn.Linear(dim_in, dim_out)
        self.key   = nn.Linear(dim_in, dim_out)
        self.value = nn.Linear(dim_in, dim_out)

    def forward(self, x):
        # x: [batch, dim_in]
        Q = self.query(x)           # [batch, dim_out]
        Kt = self.key(x).t()        # [dim_out, batch]
        V = self.value(x)           # [batch, dim_out]
        scores = F.softmax(Q @ Kt / (dim_out**0.5), dim=-1)
        return scores @ V           # [batch, dim_out]

class TransSynergyAttnNet(nn.Module):
    def __init__(self, input_dim=9608, hidden_dim=2048, attn_dim=512, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.attn = AttentionBlock(hidden_dim, attn_dim)
        self.fc2 = nn.Linear(attn_dim, hidden_dim // 2)  
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.fc1(x))   # [batch, 2048]
        x = self.attn(x)          # [batch, 512]
        x = self.dropout(x)
        x = F.relu(self.fc2(x))   # [batch, 1024]
        x = self.dropout(x)
        return self.fc3(x)        # [batch, 1]

* Input: 9608-dim feature vector per sample.

* Layers:

1. Linear(9608 → 2048) + ReLU

1. AttentionBlock(2048 → 512)

1. Dropout

1. Linear(512 → 1024) + ReLU

1. Dropout

1. Linear(1024 → 1) (regression output)

* Dropout: Controlled by setting.dropout.

2.4 Custom Components (for Attention)

![image](https://github.com/user-attachments/assets/9220f284-337e-4de6-9545-8793c7a5febe)

* These modules are only necessary if you choose "attention" as model_type.

* If you always use "mlp", you can ignore them.

