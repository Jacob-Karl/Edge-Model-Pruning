# Authorization to Submit Dissertation {#authorization-to-submit-dissertation .unnumbered}

This dissertation of , submitted for the degree of  with a Major in  and
titled "Generative Edge Compression," has been reviewed in final form.
Permission, as indicated by the signatures and dates below, is now
granted to submit final copies to the College of Graduate Studies for
approval.

::: center
  --------------------------- -- ------
  Major Professor:               
                                 Date
  Committee Members:             
                                 Date
                                 
                                 Date
                                 
                                 Date
  Department Administrator:      
                                 Date
  --------------------------- -- ------
:::

# Abstract {#abstract .unnumbered}

Abstract goes here.

# Acknowledgements {#acknowledgements .unnumbered}

Acknowledgements are the hardest part of a thesis to write because
they're the only bit most people read.

::: center
\
Thank the people who really matter
:::

# Introduction {#chap:introduction}

Among machine learning models edge models are those that have been
highly optimized in order to reduce their parameter size and computation
time. As model compression techniques are often tailored to a given task
[@predic_possibility_2022], model architects generally do not test
alternative techniques on them. Given this, it should be possible to
further compress an already optimized model by applying other existing
techniques to it [@predic_possibility_2022].

Iterative Magnitude-based Pruning (IMP) [@frankle_lottery_2019] is a
technique where a model is gradually pruned over multiple training
iterations in order to find optimized sub-networks within the model. The
optimizations of edge models may bring them naturally closer to these
sub-networks, but they cannot reach a fully optimized sub-network
because it will always be specific to the training data. Using IMP we
may be able to pare down an already optimized model to a dataset
specific sub-network.

Although IMP is capable of finding optimized sub-networks, there is a
pruning ratio ($p$) where it begins to prune weights essential to the
task and returns sub-networks are no longer optimized. We will call the
$p$ where this change occurs the inflection point. We propose that the
inflection point for generative multi-modal models is affected by two
things.

First, the complexity of the dataset. [@fang_structural_2023] shows that
generative models that train on datasets with larger images are less
receptive to pruning and that the quality decrease is not linear.
Therefore, we expect to see the inflection point affected by the size
and complexity of our dataset; specifically, the more complex the
dataset, the closer the inflection point is to zero.

Second, the preexisting optimizations that have been made to the model.
There has been little research on this subject, so this is an intuitive
deduction, but it stands to reason that an optimized model would have
fewer redundant parameters and thus be less receptive to pruning.
Therefore, we also expect to see the inflection point closer to zero for
optimized models. [@predic_possibility_2022] demonstrates the
effectiveness of combining compression methods and shows that this does
not result in a linear quality decrease. Furthermore, there are two ways
to apply quantization to this problem; during pruning and after pruning.
[@kuzmin_pruning_2024] tests a post-pruning quantization and finds that
the methods are compatible and produce effective models. Similarly,
[@hawks_ps_2021] proposes Quantization Aware Pruning, a method for
pruning quantized models, and also finds effective models. Therefore, we
expect that a combination of the two techniques will move the inflection
point further from zero. We expect quantization aware pruning to be the
more effective of the two techniques, but the difference is likely to be
slight.

# Generative Compression of the Vision Stack {#chap:incredible-discovery}

### Related Work

#### The Lottery Ticket Hypothesis

In 2019 Jonathan Frankle and Michael Carbin of MIT propose the Lottery
Ticket Hypothesis [@frankle_lottery_2019], which states that optimized
subnetworks exist within neural network that, when trained in isolation,
are able to reach or beat the accuracy of the original network. Further
research by Frankle and Carbin [@frankle_linear_2020]
[@frankle_stabilizing_2020] demonstrated that whether or not a model is
receptive to iterative pruning is dependent on its relative pruning
stability. This modifies the initial iterative algorithm to include a
warmup period that allow optimized sub-networks to be found for larger
models.

Research has also found that optimized sub-networks are generalizable
across both network architecture and datasets. [@morcos_one_2019] finds
that winning tickets can be found that are transferable across datasets.
Additionally, they find that generalized tickets from larger datasets
transferred between models better. [@chen_elastic_nodate] finds that
lottery tickets can be found that generalize for architectural
components. These \"elastic\" tickets are found to be less effective
than sub-networks found using traditional IMP, but they are more
effective than existing pruning-at-initialization methods.

#### Quantization and Pruning

Quantization is the other principal method for model optimization. Given
it's relative ease of use quantization is an important comparison for
other optimization methods. [@kuzmin_pruning_2024] finds that eight and
four bit methods of quantization are equivalent to one-shot pruning of
25% and 50% density respectively. Furthermore [@predic_possibility_2022]
demonstrates that using multiple optimization techniques in tandem
results in a non-linear decrease in overall accuracy.

[@hawks_ps_2021] introduced quantization aware pruning, a simple fusion
of IMP and quantization aware training. They were able to achieve
superior results using this method than either models pruned using IMP
or quantized models.

### Iterative Magnitude-based Pruning with Rewinding

We have a model $f(x;\theta)$, parameterized by $\theta$ where $x$ is
the input. The subnetwork of $f$ is an element-wise multiplication of
$\theta$ and a pruning mask $m$. $m$ is a binary mask of the same
dimensionality as $\theta$ with $p\%$ of its values set to 0. The
subnetwork of $f$ is represented as $f(x;\theta\circ m)$. A subnetwork
is considered optimized if it can be trained to match or surpass the
accuracy of the original model. Iterative Magnitude Pruning with
Rewinding (IMP) is an algorithm that finds optimized subnetworks via the
following steps [@b11].

1.  Initialize m as all ones.

2.  Train $f(x\;\theta_0\circ m)$ for r steps to get $\theta_r$.

3.  Continue to train $f(x;\theta_r\circ m)$ until the network is well
    trained, resulting in $\theta_{r+1}$.

4.  Remove $p\%$ of the weights with the smallest magnitude from
    $\theta_{r+1}\circ m$ and update $m$.

5.  Reset the parameters back to $\theta_r$.

6.  Repeat steps 3-5.

### Models

Research on the subject of compact VLMs shows that they generally fall
into one of two categories depending on the nature of their
optimizations. These are models that reduce vision tokens mathematically
and models that reduce vision tokens via their architecture. The edge
models chosen to represent the two categories for this experiment are
FastVLM[@vasu_fastvlm_2025], SmolVLM[@marafioti_smolvlm_2025], and
MiniCPM ([@yao2024minicpm], [@yu2025minicpmv45cookingefficient]).

SmolVLM compresses image tokens within the model via a technique called
pixel shuffle, whereby a larger single channel image is compressed into
a smaller multi-channel image. This technique exponentially reduces the
number of image tokens but increases the density by the same amount.
SmolVLM's pixel shuffle does not fundamentally change the function of a
convolutional layer, so we can expect IMP to simply prune low-magnitude
convolutions.

FastVLM uses a hybrid image encoder to allow for internal image
downsampling. Via a module called "FastViTHD" convolution layers are
combined with transformer blocks to learn which image tokens are
important and allow unimportant tokens to be removed via downsampling
layers. Because of this, we can expect IMP to simply propagate these
learned decisions to higher layers of the model.

MiniCPM also performs image token compression, but does so via the use
of a 2D-Resampler. For each image they estimate an ideal number of image
slices and then use learnable queries to produce a fixed-length image
token sequence for each slice. This model has also undergone an
extensive pre-training regimen. It is unlikely that this will affect the
model during IMP other than to improve general performance.

### Datasets

A core component of this experiment is that the effectiveness of IMP
depends on the complexity of the dataset. As such, the models will be
trained on three visual question answer datasets of varying size and
complexity. The simplest is the VQA-RAD dataset [@lau2018dataset], a set
of basic radiology image-question pairs. The images in this dataset are
all single channel images and the questions and answers average around
40 characters in length. Additionally, the language used in VQA-RAD is
less technical than other medical datasets.

The second dataset is Kvasir-VQA-x1 [@Gautam2025Jun], a dataset of
gastrointestinal endoscopy image-question pairs. The images in this
dataset are three channel color images and often contain in-image
annotations. The question answer pairs in this dataset are also more
complicated, using more complex terminology and expecting longer
answers. The questions also often refer to the specific annotations
present in the images.

The final and most complicated dataset is VQAonline [@chen2024fully], a
multi-domain dataset of long form questions with context. This dataset
pairs questions with context and expects much more detailed responses
from the model, dramatically increasing the complexity of the language
component of the task. Additionally, the images contain a high diversity
of objects rather than the narrow focus of images of the previous two
datasets.

Each of these datasets was chosen because they share similarities with
the datasets of higher and/or lower complexity. Both the VQA-RAD dataset
and the Kvasir dataset are single domain datasets that have a low
language requirement, and both the Kvasir dataset and the VQAonline
dataset involve larger multi-channel images.

### Experiment

We propose to test IMP on the vision stack of three models with three
datasets of increasing complexity in order to determine the limit of
compression on edge models. [@frankle_linear_2020] finds that IMP is
more effective when applied after the model has already completed 80% of
its training, so each model will only have IMP applied to the final 20%
of training. Each model will have IMP performed on them in 10%
increments.

It is generally accepted that for vision language models that the vision
stack is less dense than the language stack ($cite this$). As such we
should expect the vision component of these models to be the most
receptive to our pruning technique. Additionally, each of our selected
models have optimizations primarily in the vision stack which means that
this is the only component we need to prune in order to determine how
model optimizations interact with IMP.

[@fang_structural_2023] found that generative models began to
significantly lose accuracy past 50% sparsity for all models and
datasets. However given that we only prune the vision component of the
model we should expect to see the inflection point move closer to zero
for models trained on datasets with more complicated images. We also
expect the inflection point to change depending on the models
optimization. Specifically, models with mathematical optimizations will
be less receptive to IMP than models with architectural optimization,
and both will be less receptive than an unoptimized model. The effects
of quantization on these models further affect the movement of the
inflection point. Increasing quantization should move the inflection
point away from zero, but at the expense of the models being less
accurate overall.

These models will be compared against the same model/dataset
combinations pruned without the use of IMP. The same 80%/20% training
split will be applied here as well with the final 20% of the training
working as recovery.

### Environment

The experiments were performed using Google CoLab version 2026.07.

### Results

For the experiments we plot the evaluated average semantic similarity
score for each model/dataset combination across pruning ratio with an
error band representing the standard deviation. Also plotted is the
difference in semantic similarity score between models pruned with IMP
and models pruned without IMP. We also plot the BLEU, ROUGE, and F1
scores across pruning ratio for each model/dataset combination.

![Semantic Similarity Score Across Pruning Ratio for all
Models](./SemScore_Graph.png){#fig:placeholder width="50%"}

![Semantic Similarity Score Difference Between Models Pruned Using IMP
and Models Pruned Without IMP Across Pruning Ratio for all
Models](./Difference_Graph.png){#fig:placeholder width="100%"}

![BLEU, ROUGE-1, and f1 Score Across Pruning Ratio for all
Models](./PerfMetrics_Graph.png){#fig:placeholder width="100%"}

A number of trends were observed across both models and datasets. The
models themselves account for the behavior of the pruning algorithms
regardless of method. The FAST model sees a consistent performance drop
early in the process while the Smol and Mini models maintain accuracy up
to 90% sparsity across both pruning methods. Dataset had little bearing
on the effectiveness of either pruning method. The IMP method was
neither more or less effective than the baseline pruning with retraining
method.

# Caveats {#chap:caveats}

Put some content in here.

# Conclusion {#chap:conclusions}

The experiments show that neither optimization strategy is more or less
effective than the other. This is likely due to the limited scope of the
algorithms application. Pruning only the vision stack and leaving the
language stack alone simply does not create the kind of network
instability that pruning with rewinding is needed to compensate for. The
language component of the model is able to compensate for the reduced
information coming from the vision component.

Similarly, dataset also did not have a meaningful effect on pruning
accuracy. No correlation was found between datasets and pruning
efficacy. Datasets were consistent across models with regards to how
effectively models learned off them, but there was no correlation
between this and the datasets complexity. Once again this is because of
the language component of each model compensating for the missing vision
components.

It was observed that the models internal optimizations did affect how
they responded to pruning. Architectural optimizations, like those in
the FAST model, were much less receptive to pruning than mathematical
optimizations, like those in SmolVLM and MiniCPM. In the case of
mathematical optimization this is because they are based around
minimizing the importance of certain image patches therefore it is easy
for the pruning algorithm to find and remove the patch channels that are
of low importance. On the other hand, the architectural optimizations
rely on downsampling the tokens between layers, and so already have
fewer patch channels giving the vision stack fewer superfluous elements
to work with.

# Supplementary Information to 

## A section heading
