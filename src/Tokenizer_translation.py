import jieba
from tqdm import tqdm
from nltk import TreebankWordTokenizer
from nltk import TreebankWordDetokenizer

class BaseTokenizer:
    #类属性cls.attribute
    unk_token = '<unk>'
    pad_token = '<pad>'
    sos_token = '<sos>'
    eos_token = '<eos>'

    #实例属性self.attribute
    def __init__(self,vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        self.word2index = {word: index for index, word in enumerate(vocab_list)} #一个word2index的字典
        self.index2word = {index: word for index, word in enumerate(vocab_list)} #一个index2word的字典
        self.unk_token_index = self.word2index[self.unk_token]
        self.pad_token_index = self.word2index[self.pad_token]
        self.sos_token_index = self.word2index[self.sos_token]
        self.eos_token_index = self.word2index[self.eos_token]
    @classmethod
    def tokenize(cls,text):
        pass

    #返回编码序列
    def encode(self,text,add_sos_eos=False):
        tokens = self.tokenize(text)
        #添加起始符和结束符
        if add_sos_eos:
            tokens = [self.sos_token] + tokens + [self.eos_token]
        return [self.word2index.get(token,self.unk_token_index) for token in tokens]

    #构建并保存词表
    #注意，如果build_vocab作为一个实例方法调用，必须预先进行实例化，而实例化JiebaTokenizer需要传入词表作为参数，遂产生冲突
    #此处应将build_vocab作为类方法定义
    #类方法只能调用类属性，不能调用实例属性；可以通过类直接调用JiebaTokenizer.build_vocab
    @classmethod
    def build_vocab(cls,sentences,vocab_path):
        vocab_set = set()
        for sentence in tqdm(sentences,desc='构建词表'):
            vocab_set.update(cls.tokenize(sentence)) #updata可自动去重

        vocab_list = [cls.pad_token,cls.unk_token,cls.sos_token,cls.eos_token] + list(vocab_set)
        print(f'词表大小{len(vocab_list)}')

        with open(vocab_path,'w',encoding='utf-8') as f:
            f.write('\n'.join(vocab_list)) #每个词一行

    #用来直接实例化JiebaTokenizer
    #同样的，不能是实例方法，因为我们需要通过这个方法进行实例化
    @classmethod
    def from_vocab(cls,vocab_path):
        with open(vocab_path,'r',encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)

#中文子类
class ChineseTokenizer(BaseTokenizer):
    @classmethod
    def tokenize(cls,text):
        return list(text) #直接按单个字符切割

#英文子类
class EnglishTokenizer(BaseTokenizer):
    #TreebankWordTokenizer()必须设置成类属性
    #因为build_vocab在创建词表时，需要调用tokenize方法，但此时：
        #还没有创建tokenizer实例
        #需要的时类级别的分词能力；且分词器应该是无状态的，可以被所有实例共享
        #因此通过类属性+静态方法实现
    tokenizer = TreebankWordTokenizer()
    detokenizer = TreebankWordDetokenizer()

    @classmethod
    def tokenize(cls,text):
        return cls.tokenizer.tokenize(text)

    def decode(self,indexes):
        tokens = [self.index2word[index] for index in indexes]
        return self.detokenizer.detokenize(tokens)


if __name__ == '__main__':
    pass

