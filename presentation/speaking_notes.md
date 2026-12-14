# Speaking notes

These notes are also in the notes pane of each slide, so they appear in PowerPoint's Presenter View during
the Zoom call. Only the slides are shared with the audience.

- **SAY:** the script to speak. In total it takes about 13 minutes at a calm pace.
- **IF ASKED:** short backup answers. Do not read them unless someone asks.
- **Q&A** answers are on the last slide.

## Slide 1: Title

**Before the call (do not read)**
- Open the slides in PowerPoint and start Slide Show with Presenter View.
- In Zoom, use Share Screen and pick the PowerPoint slide show window, not the whole desktop, so the notes stay
  private. With one monitor, test this before the call. If Presenter View cannot be hidden, print or open these
  notes on a second device.
- Camera on, face visible, good light in front of you. Mute notifications.
- Keep the final report PDF open in another window for questions.
- Target: 13 minutes. If you are behind, shorten slide 10 (say only the last paragraph).

**SAY** (about 35 s)

Hello, my name is Oğuz Kağan Göçmez, and this is my final presentation for the EE 311 course project. I worked
on this project alone. The topic is predicting the heating load and the cooling load of residential buildings
with machine learning. I will start with the goal. Then I will go through the data, the models
and the results, and I will finish with what I learned.

## Slide 2: Goal: estimate two energy loads from eight design choices

**SAY** (about 1 min)

The heating load and the cooling load tell us how much heating and cooling a building needs. Designers use them
to choose the size of the heating and air conditioning equipment. Normally they are computed with simulation
software, which takes time and needs an expert.

In this project a machine learning model learns from buildings that were already simulated. The inputs are eight
design parameters, such as the surface area, the height and the window area. The outputs are two numbers, so this
is a regression problem.

I had three objectives. First, repeat the evaluation of the original paper with more models. Second, tune the best
models and compare them with published results. Third, test something that the original paper did not test: how
well the models work on a building shape they have never seen.

**IF ASKED**
- Units: the papers I read do not all state a unit; Sajjad et al. use kWh/m². The errors are in the same unit as the loads.
- The buildings were simulated in Ecotect for the climate of Athens.

## Slide 3: 768 buildings, but only 12 different shapes

**SAY** (about 1 min 10 s)

The dataset is the Energy Efficiency dataset from the UCI repository. It was created by Tsanas and Xifara in 2012
and has 768 simulated buildings.

The important point is how the buildings were generated. There are only 12 building shapes. Each shape is combined
with 4 orientations and 16 window options. So every shape appears 64 times. This will be very important later.

The chart shows the heating load against the relative compactness, which identifies the shape. Each column of
points is one shape. You can see two groups: the one-story buildings have low loads and the two-story buildings
have high loads. You can also see that the relationship is not a straight line.

The data had no missing values and no duplicates. I only standardized the inputs for the models that are sensitive
to scale, and I did this inside the training folds, so that no information leaks from the test data.

**IF ASKED**
- 16 window options: 3 glazing areas × 5 distributions, plus the buildings with no windows.
- All buildings have the same volume, 771.75 m³.
- Mean heating load: 13.34 for one-story and 31.28 for two-story buildings.

## Slide 4: Height and roof area relate most strongly to the loads

**SAY** (about 1 min)

Before training models, I measured how each input is related to the loads. I used the Spearman rank correlation,
because none of the variables is normally distributed. The chart shows the correlation with the heating load.

The overall height and the roof area have the strongest correlation. Relative compactness and surface area have
exactly the same strength with opposite signs. This is because all buildings have the same volume, so these two
inputs carry the same information.

The orientation looks useless here, with a correlation of zero. But I looked closer. I compared buildings that
differ only in their orientation. For four of the two-story shapes, the cooling load changes by about 4 to 9 units
when only the orientation changes. The effect does not go in one direction, so the correlation cannot see it.

**IF ASKED**
- Mutual information was also computed: compactness and surface area are highest (1.72 for heating).
- Glazing area distribution is not significant at 5% (p = 0.058 heating, 0.198 cooling).
- Example: shape 0.79 without windows has a cooling load of about 38–39 for orientations 2 and 5, but about 31 for
  orientations 3 and 4.

## Slide 5: Six models, tested like the reference paper

**SAY** (about 1 min)

I compared six models from scikit-learn. Two of them are linear: the normal linear regression, and a robust version
that is close to the linear model of the original paper. Then k-nearest neighbors, which averages the most similar
buildings. Then support vector regression, which fits a smooth nonlinear function. And two models based on decision
trees: random forest, which averages many trees, and gradient boosting, where each new tree corrects the errors of
the previous ones.

To test them, I used the same protocol as the paper: 10-fold cross-validation, repeated one hundred times. So each
model is trained and tested one thousand times for each load.

I used the same three error measures as the paper. Here I will show the mean absolute error, which is the average
size of the error. Lower is better.

**IF ASKED**
- Untuned settings: k = 5 neighbors, SVR with C = 100, random forest with 300 trees, gradient boosting with 100
  trees of depth 3. Everything else is the scikit-learn default.
- A separate model is trained for each load.

## Slide 6: Before tuning, tree-based models are the most accurate

**SAY** (about 50 s)

Here are the results before any tuning. Orange is the heating load and blue is the cooling load. Shorter bars are
better.

The random forest is the best model for both loads, with an error of 0.31 for heating and 0.98 for cooling. Gradient
boosting is very close. The two linear models have the largest errors, more than 2 units for both loads.

On the right are the numbers of the original paper. My linear models give almost the same errors as its linear
model, which suggests that I repeated the protocol correctly. My random forest is better than the one in the paper.
I do not know the exact reason; the settings and the software may be different.

**IF ASKED**
- For cooling, gradient boosting has a lower MSE than the random forest (2.26 vs 2.59), so it makes fewer large
  errors.
- MRE of the untuned random forest: 1.32% heating, 3.37% cooling.

## Slide 7: Tuning makes gradient boosting the clear winner

**SAY** (about 1 min 05 s)

Next, I tuned the three best models. The search tried 40 random combinations of settings for each model and kept
the one with the lowest error.

Gradient boosting improved the most. For heating, the error went from 0.33 to 0.20. For cooling, it went from 1.02
to 0.37. The best settings use one thousand trees instead of one hundred, and the trees are deeper. Support vector
regression also improved, but the random forest almost did not change.

There is a possible problem here. I chose the settings and measured the error on the same data, so the result can
look too good. To check this, I used nested cross-validation: the whole search is repeated without seeing the test
fold. The fair numbers, on the right, are 0.21 for heating and 0.41 for cooling. Gradient boosting is still clearly
the best.

**IF ASKED**
- Selected settings: learning rate 0.138, depth 4 (heating) and 6 (cooling), 1000 trees.
- SVR: C ≈ 2050, gamma ≈ 0.064, epsilon ≈ 0.042.
- The nested CV uses a single 10-fold split, so it is noisier than the repeated CV.

## Slide 8: The errors are lower than in the reference paper

**SAY** (about 55 s)

Here I compare my best model with other studies on the same dataset. The original paper had an error of 0.51 for
heating and 1.42 for cooling with its random forest. Castelli and colleagues used genetic programming and reached
0.51 and 1.18. My nested result is 0.21 and 0.41. So the error is about 2.4 times lower for heating and about 3.5
times lower for cooling than the original paper.

I want to be careful here. I do not claim that this is the best published result. Another paper lists several
studies with lower errors. I did not read those original papers, so I could not check how they were tested, and I
did not include them in the table. Also, the values of Castelli and colleagues are medians, and the others are
means.

**IF ASKED**
- Žegklitz and Pošík report RMSE on 100 random 70/30 splits: 0.51 heating (RF), 1.28 cooling (SVR). Mine is about
  0.32 and 0.57.
- Lower values listed by Sajjad et al. go down to 0.037 heating and 0.127 cooling, with unchecked protocols. Some
  of Sajjad et al.'s own numbers are inconsistent (an RMSE smaller than the MAE), so I did not use them.

## Slide 9: On a shape it has never seen, every model gets much worse

**SAY** (about 1 min 25 s)

Now I come to the most important part of the project. Remember that the data has only 12 shapes, and every shape
appears 64 times. When we split the data randomly, buildings with the same shape are in both the training data and
the test data. So the model mostly recognizes shapes that it already knows. But a designer who draws a new building
has a new shape.

To test this case, I left out one whole shape, trained on the other 11 shapes, and tested on the shape that was left
out. I repeated this for all 12 shapes.

The chart shows the heating load. Gray is the error on random splits, and orange is the error on new shapes. Every
model became much worse. The best error for heating went from 0.20 to about 3.5, which is about 17 times larger. For
cooling it was about 10 times larger.

The order also changed. The simple models, which were the weakest before, are now the best. The tuned support vector
regression failed completely, with an error of almost 18.

**IF ASKED**
- Best on unseen shapes: k-NN 3.46 for heating, robust linear 3.75 for cooling.
- None of the five papers I read tests on unseen shapes; this is my own addition.
- The original paper itself warns that the models work only for buildings that resemble the training data.

## Slide 10: Why trees fail on shape 0.74

**SAY** (about 1 min 10 s)

To understand why the tree models fail, I looked at each shape separately. One interesting case is the shape with a
compactness of 0.74. The linear model predicts it well, with an error of 1.85, but the random forest has an error of
more than 10.

This is the most compact one-story building. So its compactness and surface area are right at the border between
the one-story and the two-story buildings.

I grouped the 300 trees of the random forest by the first question that each tree asks. About half of them first ask
about the compactness or the surface area. These trees put the building together with the two-story buildings and
predict about 33. The other half first ask about the roof area or the height. They predict about 12, and the true
value is 11.9. So the forest averages one right answer and one wrong answer.

**IF ASKED**
- Exact split: 151 trees on compactness or surface area, 149 on roof area or height.
- Shapes 0.82 and 0.79 are hard for every model: their loads do not follow their neighbors (0.79 has the highest
  mean heating load, 38.6).

## Slide 11: Tuning for new shapes helps a little

**SAY** (about 1 min 05 s)

Then I asked whether tuning can help if it is done in the right way. I repeated the search, but this time every
setting was scored on shapes that were not in the training data.

Support vector regression changed the most. It went from the worst model, with an error of almost 18, to the best
model for heating, with an error of 3.1. The search chose much simpler settings for it. For cooling, k-nearest
neighbors became the best, with an error of 3.3.

So the first lesson is that we should choose the settings with the same kind of test as the real use of the model.
The second lesson is that tuning has a limit. The errors are still about 8 to 15 times larger than on random
splits. I think the reason is that 12 shapes do not give enough variety.

**IF ASKED**
- The search was nested: for each left-out shape, it used only the other 11 shapes, in 4 groups.
- k-NN chose 50 neighbors for heating and 100 for cooling. The tree models gained little.

## Slide 12: What I learned, and what comes next

**SAY** (about 1 min 10 s)

Let me summarize. For a known building shape with a new orientation or new windows, I recommend the tuned gradient
boosting model. Its error is 0.21 for heating and 0.41 for cooling. For a new building shape, I recommend support
vector regression for heating and k-nearest neighbors for cooling, both tuned with the grouped test. But we have to
accept a much larger error, about 3 units.

The main thing I learned is that the way we test a model can change the conclusion completely.

Some parts of my plan are not finished, and they are my future work. I want to remove the redundant inputs for the
tree models. I also want to measure the input importance in a better way, because my result for the window area
does not agree with the original paper. But the most useful step would be to simulate more building shapes.

**IF ASKED**
- Limitations: the loads are simulated, not measured; with only 12 shapes the unseen-shape errors are uncertain;
  the nested CV was not repeated.

## Slide 13: Thank you. Questions?

**SAY** (about 10 s)

That was my project. The full list of references is in the final report. Thank you for listening, and I am happy to
answer your questions.

**Q&A (short answers)**
- *Why repeat the CV 100 times?* To match the original paper and to get stable averages. With 10 repetitions the
  errors changed by at most 0.02.
- *What is nested CV?* The tuning is done again inside each training part, so the test part is never seen while
  choosing the settings. It gives a fair error for a tuned model.
- *Are your results the best published?* They are better than the reference study and the other papers I could
  check, but some papers report lower errors with different protocols, so I do not claim the best result. My main
  contribution is the test on unseen shapes.
- *Why do the models fail on new shapes?* There are only 12 shapes, so the models learn to recognize them instead
  of learning how shape changes the load. Some shapes also do not follow the trend of their neighbors.
- *Why is your random forest better than the paper's?* I do not know exactly. The settings and the software are
  different; the linear models match the paper, so the protocol itself looks right.
- *Why does your feature importance disagree with the paper?* The paper uses a different importance measure. I
  used the built-in random forest importance, which also splits the credit between the two redundant inputs. A
  permutation test with a random probe is in my future work.
- *Why gradient boosting and not a neural network?* For a small tabular dataset of 768 rows, tree ensembles are a
  strong and simple choice. A neural network could be tried, but the limit for new shapes is the data, not the model.
- *Did you try a better model after the report?* Yes, a Gaussian process with orientation and glazing area
  distribution one-hot encoded. With the same nested CV it reached about 0.14 for heating and 0.24 for cooling. It is
  not in the report, so I did not include it in the slides, and I did not test it on unseen shapes.
- *What is a Gaussian process?* It predicts a building's load as a weighted average of all training buildings, where
  the weights come from a kernel that measures how similar two buildings are. It learns how much each input matters,
  works well on small, smooth data like this simulated dataset, and also gives an uncertainty for each prediction.
- *Which model would you use in practice?* It depends on the use: gradient boosting for new variants of known
  shapes, SVR or k-NN with grouped tuning for new shapes, and more simulated shapes if possible.
