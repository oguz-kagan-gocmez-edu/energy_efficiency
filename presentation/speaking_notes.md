# Speaking notes

The same text is in the notes pane of each slide. Target length: about 13 minutes.

## Slide 1: Machine Learning Prediction of Heating and Cooling Loads of Residential Buildings

(about 35 s)

Hello, my name is Oğuz Kağan Göçmez, and this is my final presentation for the EE 311 course project. I worked on this project alone. The topic is predicting the heating load and the cooling load of residential buildings with machine learning. I will start with the goal and the schedule. Then I will go through the data, the models and the results, and I will finish with what I learned.

## Slide 2: Goal: estimate two energy loads from eight design choices

(about 1 min 05 s)

The heating load and the cooling load tell us how much heating and cooling a building needs. Designers use them to choose the size of the heating and air conditioning equipment. Normally they are computed with simulation software, which takes time and needs an expert.

In this project a machine learning model learns from buildings that were already simulated. The inputs are eight design parameters, such as the surface area, the height and the window area. The outputs are two numbers, so this is a regression problem.

I had three objectives. First, repeat the evaluation of the original paper with more models. Second, tune the best models and compare them with published results. Third, test something that the original paper did not test: how well the models work on a building shape they have never seen.

## Slide 3: Subtasks and final schedule

(about 30 s)

This table shows the subtasks with the planned week and the week in which each was completed. Since I am the only team member, I was responsible for all of them.

The modelling work went faster than planned, and the midterm report and the final run were later than planned.

The input importance analysis is only partly finished, and I will come back to that in the future work.

## Slide 4: 768 buildings, but only 12 different shapes

(about 1 min 10 s)

The dataset is the Energy Efficiency dataset from the UCI repository. It was created by Tsanas and Xifara in 2012 and has 768 simulated buildings.

The important point is how the buildings were generated. There are only 12 building shapes. Each shape is combined with 4 orientations and 16 window options. So every shape appears 64 times. This will be very important later.

The chart shows the heating load against the relative compactness, which identifies the shape. Each column of points is one shape. You can see two groups: the one-storey buildings have low loads and the two-storey buildings have high loads. You can also see that the relationship is not a straight line.

The data was clean, so I only standardized the inputs for the models that are sensitive to scale. I did this inside the training folds, so that no information leaks from the test data.

## Slide 5: Height and roof area relate most strongly to the loads

(about 1 min 00 s)

Before training models, I measured how each input is related to the loads. I used the Spearman rank correlation, because none of the variables is normally distributed. The chart shows the correlation with the heating load.

The overall height and the roof area have the strongest correlation. Relative compactness and surface area have exactly the same strength with opposite signs. This is because all buildings have the same volume, so these two inputs carry the same information.

The orientation looks useless here, with a correlation of zero. But I looked closer. I compared buildings that differ only in their orientation. For four of the two-storey shapes, the cooling load changes by about 4 to 9 units when only the orientation changes. The effect does not go in one direction, so the correlation cannot see it.

## Slide 6: Six models, tested like the reference paper

(about 1 min 05 s)

I compared six models from scikit-learn. Two of them are linear: the normal linear regression, and a robust version that is close to the linear model of the original paper. Then k-nearest neighbors, which averages the most similar buildings. Then support vector regression, which fits a smooth nonlinear function. And two models based on decision trees: random forest, which averages many trees, and gradient boosting, where each new tree corrects the errors of the previous ones.

To test them, I used the same protocol as the paper. This is 10-fold cross-validation, repeated one hundred times. So each model is trained and tested one thousand times for each load.

I used the same three error measures as the paper. Here I will show the mean absolute error, which is the average size of the error. Lower is better.

## Slide 7: Before tuning, tree-based models are the most accurate

(about 50 s)

Here are the results before any tuning. Orange is the heating load and blue is the cooling load. Shorter bars are better.

The random forest is the best model for both loads, with an error of 0.31 for heating and 0.98 for cooling. Gradient boosting is very close. The two linear models have the largest errors, more than 2 units for both loads.

My linear models give almost the same errors as the linear model in the paper. This suggests that I repeated the protocol correctly. My random forest is better than the one in the paper. I do not know the exact reason, but the settings and the software may be different.

## Slide 8: Tuning makes gradient boosting the clear winner

(about 1 min 05 s)

Next, I tuned the three best models. The search tried 40 random combinations of settings for each model and kept the one with the lowest error.

Gradient boosting improved the most. For heating, the error went from 0.33 to 0.20. For cooling, it went from 1.02 to 0.37. The best settings use one thousand trees instead of one hundred, and the trees are deeper. Support vector regression also improved, but the random forest almost did not change.

There is a possible problem here. I chose the settings and measured the error on the same data, so the result can look too good. To check this, I used nested cross-validation. This means that the whole search is repeated without seeing the test fold. The fair numbers are 0.21 for heating and 0.41 for cooling. Gradient boosting is still clearly the best.

## Slide 9: The errors are lower than in the reference paper

(about 55 s)

Here I compare my best model with other studies on the same dataset. The original paper had an error of 0.51 for heating and 1.42 for cooling with its random forest. Castelli and colleagues used genetic programming and reached 0.51 and 1.18. My nested result is 0.21 and 0.41. So for heating the error is less than half of the original paper, and for cooling it is less than one third.

I want to be careful here. I do not claim that this is the best published result. Another paper lists several studies with lower errors. I did not read those original papers, so I could not check how they were tested, and I did not include them in the table.

## Slide 10: On a shape it has never seen, every model gets much worse

(about 1 min 25 s)

Now I come to the most important part of the project. Remember that the data has only 12 shapes, and every shape appears 64 times. When we split the data randomly, buildings with the same shape are in both the training data and the test data. So the model mostly recognizes shapes that it already knows. But a designer who draws a new building has a new shape.

To test this case, I left out one whole shape, trained on the other 11 shapes, and tested on the shape that was left out. I repeated this for all 12 shapes.

The chart shows the heating load. Gray is the error on random splits, and orange is the error on new shapes. Every model became much worse. The best error for heating went from 0.20 to about 3.5, which is about 17 times larger. For cooling it was about 10 times larger.

The order also changed. The simple models, which were the weakest before, are now the best. The tuned support vector regression failed completely, with an error of almost 18.

## Slide 11: Why trees fail on shape 0.74

(about 1 min 10 s)

To understand why the tree models fail, I looked at each shape separately. One interesting case is the shape with a compactness of 0.74. The linear model predicts it well, with an error of 1.85, but the random forest has an error of more than 10.

This is the most compact one-storey building. So its compactness and surface area are right at the border between the one-storey and the two-storey buildings.

I grouped the 300 trees of the random forest by the first question that each tree asks. About half of them first ask about the compactness or the surface area. These trees put the building together with the two-storey buildings and predict about 33. The other half first ask about the roof area or the height. They predict about 12, and the true value is 11.9. So the forest averages one right answer and one wrong answer.

## Slide 12: Tuning for new shapes helps a little

(about 1 min 05 s)

Then I asked whether tuning can help if it is done in the right way. I repeated the search, but this time every setting was scored on shapes that were not in the training data.

Support vector regression changed the most. It went from the worst model, with an error of almost 18, to the best model for heating, with an error of 3.1. The search chose much simpler settings for it. For cooling, k-nearest neighbors became the best, with an error of 3.3.

So the first lesson is that we should choose the settings with the same kind of test as the real use of the model. The second lesson is that tuning has a limit. The errors are still about 8 to 15 times larger than on random splits. I think the reason is that 12 shapes do not give enough variety.

## Slide 13: What I learned, and what comes next

(about 1 min 10 s)

Let me summarize. For a known building shape with a new orientation or new windows, I recommend the tuned gradient boosting model. Its error is 0.21 for heating and 0.41 for cooling. For a new building shape, I recommend support vector regression for heating and k-nearest neighbors for cooling, both tuned with the grouped test. But we have to accept a much larger error, about 3 units.

The main thing I learned is that the way we test a model can change the conclusion completely.

Some parts of my plan are not finished, and they are my future work. I want to remove the redundant inputs for the tree models. I also want to measure the input importance in a better way, because my result for the window area does not agree with the original paper. But the most useful step would be to simulate more building shapes.

## Slide 14: Thank you for listening

(about 10 s)

That was my project. The full list of references is in the final report. Thank you for listening.
