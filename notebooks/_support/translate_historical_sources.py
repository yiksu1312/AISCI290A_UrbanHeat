from pathlib import Path
import json,re,hashlib
R=Path.cwd(); pattern=re.compile(r'[\u3400-\u9fff]')
def get_strings(data):
    result=[]
    def visit(x):
        if isinstance(x,dict):
            for v in x.values(): visit(v)
        elif isinstance(x,list):
            for v in x: visit(v)
        elif isinstance(x,str) and pattern.search(x) and x not in result: result.append(x)
    visit(data)
    return result

def apply(name, make):
    p=R/name; original=p.read_bytes(); data=json.loads(original.decode('utf-8-sig')); strings=get_strings(data)
    translated=make(strings)
    assert len(translated)==len(strings),(name,len(translated),len(strings))
    mapping=dict(zip(strings,translated))
    def replace(x):
        if isinstance(x,dict): return {k:replace(v) for k,v in x.items()}
        if isinstance(x,list): return [replace(v) for v in x]
        if isinstance(x,str): return mapping.get(x,x)
        return x
    data=replace(data)
    data['_translation']={'language':'English','date':'2026-11-18',
        'original_snapshot_sha256':hashlib.sha256(original).hexdigest(),
        'status':'English rendering of non-English text in the local snapshot; original source chats were not changed. Not a verbatim-language export.',
        'unique_strings_translated':len(strings)}
    text=json.dumps(data,ensure_ascii=False,indent=2)
    assert not pattern.search(text),name
    p.write_text(text+'\n',encoding='utf-8')
    print(name,len(strings),'unique strings translated')

def initial(s):
    t=[None]*30
    t[0]='All right, one line at a time. Input-to-hidden weights: three inputs times five hidden neurons equals fifteen. Hidden biases: five. Hidden-to-output weights: five hidden neurons times two output neurons equals ten. Output biases: two. Add fifteen, five, ten, and two: thirty-two trainable parameters. Would you like the same breakdown for ten hidden neurons?'
    t[1]='Yes, one line at a time.'
    t[2]='Count them all together.'
    t[3]='Include the hidden-to-output part: five hidden neurons connect to two outputs, giving ten weights and two output biases. The full count is fifteen input-to-hidden weights, five hidden biases, ten hidden-to-output weights, and two output biases: thirty-two. Increasing the hidden layer from five to ten increases capacity but does not guarantee accuracy on new data; it can memorize noise, so check validation. Would a line-by-line calculation or table be clearer?'
    t[4]='Please focus on how to calculate the hidden-layer part.'
    t[5]='Focus on the hidden layer step by step. Each of five hidden neurons receives all three inputs, so it needs three weights: three times five equals fifteen. Each hidden neuron also has a bias, adding five. Thus fifteen weights plus five biases directly concern this layer. Do you want only input-to-hidden, or also the ten hidden-to-output weights?'
    t[6]='Yes, start with question one: a short English answer, then an explanation in Chinese.'
    t[7]='''Question 1, Boolean indexing: Create a mask requiring age >=18 and score >=70, then use .loc to select those rows and the name/score columns, and return a copy. Explanation: combine conditions with &, not and; choose columns after the comma and use .copy().

Question 2: in checks dictionary keys, not values; use d.values() to check values. Look for scores among values rather than names among keys.

Question 3: call seaborn.scatterplot(data=cars, x="weight", y="horsepower", hue="origin"). Each row is one point, coloured by origin.

Question 4: A predicts True then False, giving 100% accuracy. B predicts True then True, giving 50%. A's average log loss is about 0.511; B's is about 0.857. Use the true-class probability: A gives 0.6 for both cases, while B is confidently wrong on the second and incurs a larger penalty.

Question 5: select the linear model with lower validation error. The flexible model overfits more; validation error eighteen versus ten matters more than training accuracy. Lower training error can mean fitting noise, not generalization.

Question 6: fifteen input-to-hidden weights, ten hidden-to-output weights, and seven biases total thirty-two. A wider hidden layer need not generalize better and may overfit.'''
    t[8]='All right, then explain in English and Chinese, starting from...'
    t[9]='Which question should we start with? Shall we begin with question one, giving a short English answer and then a Chinese explanation for each?'
    t[10]=r'''The subscript F denotes the Frobenius norm of the whole matrix: ||A||_F is the square root of the sum of squared entries. Here the norm is squared, so ||A||_F^2 is just that sum, without taking a square root.
For residual matrix [[1,0],[-1,0],[0,0]], the squared norm is 1^2+0^2+(-1)^2+0^2+0^2+0^2=2. F identifies the matrix norm, not a number to substitute.'''
    t[11]='What does the F at the lower right stand for?'
    t[12]='I do not understand how this was obtained.'
    t[13]='''v1 is the direction of greatest data variation, not a data point. (1,0) is horizontal and (0,1) vertical, so choosing (0,1) projects along feature two. Here covariance S=[[1,0],[0,3]]: feature variances are 1 and 3 and covariance is zero. Thus the principal axes are coordinate axes and the larger variance is vertical.

For any unit direction (a,b), a^2+b^2=1 and score variance is a^2+3b^2=1+2b^2. Maximize it with b^2=1 and a=0; choosing b=1 gives v1=(0,1). This shortcut relies on zero covariance; in general the optimal direction may be oblique, so comparing two column variances alone is insufficient.'''
    t[14]='What about this question?\n\n[User attached 1 image; image contents were not included]'
    t[15]='''This is a complete PCA calculation including finding the first direction. The centred matrix is Xc=[[1,1],[-1,1],[0,-2]]. Both columns sum to zero, so do not centre again.

(a) Rows are observations and columns are features: n=3, p=2.

(b) S=Xc^T Xc/(n-1). The cross-product matrix is [[1^2+(-1)^2+0^2,1*1+(-1)*1+0*(-2)],[1*1+(-1)*1+0*(-2),1^2+1^2+(-2)^2]]=[[2,0],[0,6]]. Divide by two: S=[[1,0],[0,3]]. Variances are 1 and 3 and covariance zero. The first direction is v1=(0,1)^T, corresponding to eigenvalue 3. The opposite sign (0,-1)^T is equally valid and reverses scores.

(c) Scores z1=Xc v1=(1,1,-2)^T. This selects the second column, since the retained direction is vertical.

(d) Reconstruction Xhat_c=z1 v1^T=[[0,1],[0,1],[0,-2]]. It retains column two and sets column one to zero. Residuals are [[1,0],[-1,0],[0,0]], and squared Frobenius error is 1^2+(-1)^2=2. F refers to the whole matrix, and squared error needs no square root.

(e) Retained squared variation is ||z1||^2=1+1+4=6. Total ||Xc||_F^2=1+1+1+1+0+4=8. PVE=6/8=3/4=75%. Check total 8 = retained 6 + lost 2.

Summary: n=3, p=2; v1=(0,1)^T; scores (1,1,-2)^T; reconstruction retains the second column; squared error 2; explained variance 75%.'''
    t[16]='Why are the log-odds zero?'
    t[17]='Log-odds are ln[p/(1-p)]. At passing probability p=0.5, failure also has probability 0.5, so odds=0.5/0.5=1 and log-odds=ln(1)=0 because e^0=1. Zero log-odds means equally likely outcomes, not zero passing probability.'
    t[18]='How do you pronounce ln?'
    t[19]='Read ln as "natural log" or the letters "ell en". ln 8 is "natural log of eight"; -ln 8 is "negative natural log of eight"; ln 2 is "natural log of two". It is lowercase l plus n, not uppercase I plus n.'
    t[20]='''For the Irvine Project 2 pilot, start with Landsat and Dynamic World, then add elevation for modeling. Water variables can initially come from DW, so the minimum has three external raster sources.

| Dataset | Earth Engine ID | Use |
|---|---|---|
| USGS Landsat 8/9 C2 Level-2 | LANDSAT/LC08/C02/T1_L2 or LANDSAT/LC09/C02/T1_L2 | Target y: a clear summer scene over Irvine, ST_B10 and QA_PIXEL; convert to C, mask invalid pixels, and calculate each 300 m grid mean. [Landsat8](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2), [Landsat9](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2). |
| Dynamic World V1 | GOOGLE/DYNAMICWORLD/V1 | Nearby-date 10 m labels for tree, grass, shrub, built, water fractions and patch count, edge density, largest-patch vegetation fraction. Retain coordinates in GeoTIFF. [DW](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1). |
| NASA/USGS SRTM | USGS/SRTMGL1_003 | Mean 30 m elevation as a terrain control in metres. [SRTM](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003). |

Use DW water fraction and centre-to-mapped-water distance with an export buffer beyond the study edge. Optional [JRC Global Surface Water v1.4](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_GlobalSurfaceWater), ID JRC/GSW1_4/GlobalSurfaceWater, ends in 2021 and is a historical reference.

First select one Landsat and a nearby-date DW image, crop to the same small Irvine rectangle, and export both as GeoTIFF. Code generates 300 m grids, IDs, and training CSV. Check alignment and several grid means/fractions before adding DEM and expanding.'''
    t[21]='List the datasets we need.'
    t[22]='Write our work plan in a Markdown file so I can give it to Codex and work on it together.'
    t[23]='''[Project2_Urban_Heat_Work_Plan.md](sandbox:/mnt/data/Project2_Urban_Heat_Work_Plan.md) can accompany the acceptance checklist. It states the question, data/models, staged deliverables, and first action. Codex should inspect the repository/data, align Landsat temperature and DW vegetation for a small Irvine pilot, deliver a checkable 300 m grid table, and then expand and train.'''
    t[24]='Using Daniel\'s grading feedback for my previous weather prediction project, write a Project2 plan and cautions aimed at full credit in a Markdown file I can later give to Codex:\n\n'+s[24].split('1. Question and data:',1)[1].join(['1. Question and data:',''])
    t[25]='''[Project2_Urban_Heat_Codex_Plan.md](sandbox:/mnt/data/Project2_Urban_Heat_Codex_Plan.md) is ready as an Irvine LST execution plan. It maps all seven feedback categories to acceptance criteria, emphasizing the clearest prior deductions:

- Method: tune A/B separately with identical spatial folds and budgets; show train/validation loss curves.
- Results: report CV and final-test results in README, comparing MAE/RMSE on identical unseen areas.
- Reproduction: Python scripts, one entry point, configurable paths, and clean-environment verification.

Prefer another summer Landsat scene as an extension to check whether layout differences repeat across dates. Grid size and search ranges are starting suggestions, subject to course requirements and pilot feasibility.'''
    t[26]='Can I say "unseen test areas"?'
    t[27]='''Yes. "The same unseen test areas" is natural here: both models are evaluated on the same areas excluded from training and tuning.

> Once I have selected the best settings for each, I will compare their MAE and RMSE on the same unseen test areas.

Held-out emphasizes prior reservation; unseen emphasizes that training/tuning did not use those areas.'''
    t[28]='What does held-out mean?'
    t[29]='''Held-out means set aside in advance for final testing. In Irvine, reserve whole areas, train/tune elsewhere, freeze settings, then predict the same reserved areas with both models and compare with Landsat reference temperatures. "Areas" matters because a random sample of cells could sit beside training cells and produce optimistic scores.'''
    return t
apply('docs/project_records/sources/course_chat_snapshot.json',initial)

def week7(s):
    t=[None]*4
    t[0]='''Saved: [UCI AI SCI Thursday online-class study notes](https://chatgpt.com/space/page_3200919607e88191a8254af1bea6e60f). The notes include the video links, assigned segments, bilingual definitions, calculations, common mistakes, and code examples; the earlier combined code was run and checked.

The main theme is moving from computing predictions to training, selecting settings, and evaluating reliably. Gradient descent updates weights/biases using a learning rate; backpropagation calculates loss gradients. CV rotates training/validation; grid search compares specified combinations and fit counts. StandardScaler uses training means/standard deviations, Pipeline fits preprocessing within training folds, OneHotEncoder creates indicators with explicit dimensions/unknown-category handling, and f-strings format variables, decimals, and percentages.

Connect 32 network parameters to 32 gradient components: backpropagation calculates gradients, gradient descent uses them to update parameters. Connect validation comparisons to systematic selection: six combinations and five folds require 30 fits, plus one default best-configuration refit, totaling 31. Connect runnable code to credible evaluation: scaling the full data before CV leaks validation information; put StandardScaler inside the Pipeline passed to CV.

Study in this order: training mechanics, CV/grid search, Pipeline/leakage, then encoding/formatting. Be able to calculate an update and identify leakage, not merely recite definitions. This summary used the supplied list and author/official references; unavailable full video transcripts were not treated as verbatim course content.'''
    # Preserve the original English video list and translate its final request.
    t[1]=s[1][:s[1].rfind('\n\n')].rstrip()+'\n\nThese are the topics covered by Thursday\'s online class. Please analyze and record them.'
    t[2]='''Recorded as AI SCI 220 Week7 knowledge. Use the uploaded PostNotes and v2 assignment as the basis for future PS7 work; do not solve it in advance.

Actual file scope: Lecture14 has 48 PDF pages including incremental repetitions, ending at slide18 on PCA direction optimization. Lecture15 has 29 pages ending at slide16 on KNN regression/CTR. Although its title includes K-means, the body does not develop it. PS7 v2 has six questions on PCA, K-means, KNN, Lasso/Ridge, feature selection, and leakage, due Friday November20 at 11:59 pm via Gradescope. Later PreNotes material must not automatically be attributed to these PostNotes.

Lecture14 topics: dimensionality reduction; images as rows and pixel features as columns; subtracting training column means; distinguishing centred variation from mean displacement; PC1 maximizing variance; later orthogonal directions; unit vectors; dot products/transposes/shapes; scalar scores versus projected points; orthogonal residuals; norm versus squared norm; sample variance divided by n-1; translation invariance of variance; multiple observations/components; reconstruction with means added back; minimizing squared reconstruction error versus maximizing retained squared scores.

Core equations are retained below. Centred scores have mean zero, making summed squared scores proportional to sample variance. For n rows, p features, and R components, Xc is n x p, directions V are p x R, scores Z are n x R, and reconstruction is n x p. Exercises covered a centred 3x2 matrix, horizontal/oblique projection, orthogonal residuals, and four-point one-dimensional representation/reconstruction.

Lecture15 topics: document-term matrices, training vocabulary shared with new documents, case/punctuation/common-word handling, word counts losing order, separate X/y, query q, Euclidean feature distance, k-neighbour index sets, voting and class-proportion probabilities, distance/vote tie rules, 1<=k<=N, local flexible small k versus smoother large k, bias-variance, the same predicted class for every query at k=N, selecting k by CV rather than training error, regression as neighbour-response averaging, and using only publication-time information to predict future clicks. CTR=clicks/impressions; distinguish decimals from percentages. Examples covered 1/2/3-NN scatterplots, three-document distances/neighbours, and CTR regression with the same features.

PS7 topics only, with no answers:
1(a): flattened-image dimensions and PCA loadings versus scores.
1(b): explained variance versus biomass prediction/health groups and what information PCA uses.
2(a-f): manual K-means drawing, random initial groups, centroids, reassignment, convergence, and final plot.
3(a-c): 3D distance, neighbour ranking, K=1 versus K=3 classification and reasoning.
4: Lasso versus Ridge.
5: high-dimensional important variables, feature selection versus dimensionality reduction, PCA limitations and alternatives.
6: audit AI claims about PCA, response use, PC1, PVE, prediction, and leakage.

Review K-means within-cluster squares, assignment/update and initialization; L1/L2 penalties, shrinkage/zero coefficients, bias-variance and CV; high variance not necessarily predictive value; original-variable selection versus new coordinates.

Prioritize matrix shapes x^T v, Xv, zv^T; direction/score/reconstruction; norm/Frobenius error and variance; covariance/eigenvectors rather than simply choosing a column; retained/total variation; k as neighbour count rather than row number; irrelevant features, scale, and document length. Standard KNN regression cannot exceed the training-response range. Logistic regression, odds/log-odds, ln and e are recorded separately as older review rather than as content of these PostNotes.

Original mathematical expressions:
'''
    formulas=re.findall(r'\\\[(.*?)\\\]',s[2],re.S)
    t[2]+='\n\n'.join('\\['+f+'\\]' for f in formulas)
    t[3]='These are the notes for the two Week7 classes and the upcoming Problem Set7. Do not do the assignment; record all topics that appear.\n\n[User attached 3 files; file contents were not included]'
    return t
apply('docs/project_records/sources/week7/course_chat_update.json',week7)
