import jieba
from tqdm import tqdm


class JiebaTokenizer:
    #类属性cls.attribute
    unk_token = '<unk>'
    pad_token = '<pad>'

    #实例属性self.attribute
    def __init__(self,vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        self.word2index = {word: index for index, word in enumerate(vocab_list)} #一个word2index的字典
        self.index2word = {index: word for index, word in enumerate(vocab_list)} #一个index2word的字典
        self.unk_token_index = self.word2index[self.unk_token]
        self.pad_token_index = self.word2index[self.pad_token]

    @staticmethod
    #静态方法，该方法的调用与类无关,不能调用类或实例属性。可以直接使用JiebaTokenizer.tokenize直接调用，而不用预先实例化
    #这里多定义一步tokenize是为了方便以后更改分词方法/模式
    def tokenize(text):
        return jieba.lcut(text) #切成词列表

    #返回编码序列
    def encode(self,text,seq_len):
        tokens = self.tokenize(text)
        # 截取或填充到指定的长度
        if len(tokens) > seq_len:
            tokens = tokens[:seq_len]
        elif len(tokens) < seq_len:
            tokens = tokens + [self.pad_token] * (seq_len - len(tokens))
        return [self.word2index.get(token,self.unk_token_index) for token in tokens]

    #构建并保存词表
    #注意，如果build_vocab作为一个实例方法调用，必须预先进行实例化，而实例化JiebaTokenizer需要传入词表作为参数，遂产生冲突
    #此处应将build_vocab作为类方法定义
    #类方法只能调用类属性，不能调用实例属性；可以通过类直接调用JiebaTokenizer.build_vocab
    @classmethod
    def build_vocab(cls,sentences,vocab_path):
        vocab_set = set()
        for sentence in tqdm(sentences,desc='构建词表'):
            vocab_set.update(jieba.lcut(sentence)) #updata可自动去重

        vocab_list = [cls.pad_token,cls.unk_token] + list(vocab_set)
        print(f'词表大小{len(vocab_list)}')

        with open(vocab_path,'w') as f:
            f.write('\n'.join(vocab_list)) #每个词一行

    #用来直接实例化JiebaTokenizer
    #同样的，不能是实例方法，因为我们需要通过这个方法进行实例化
    @classmethod
    def from_vocab(cls,vocab_path):
        with open(vocab_path,'r') as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)


if __name__ == '__main__':
    pass

