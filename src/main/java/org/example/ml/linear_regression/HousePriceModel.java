package org.example.ml.linear_regression;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.ml.evaluation.RegressionEvaluator;
import org.apache.spark.ml.feature.OneHotEncoderEstimator;
import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.param.ParamMap;
import org.apache.spark.ml.regression.LinearRegression;
import org.apache.spark.ml.regression.LinearRegressionModel;
import org.apache.spark.ml.tuning.ParamGridBuilder;
import org.apache.spark.ml.tuning.TrainValidationSplit;
import org.apache.spark.ml.tuning.TrainValidationSplitModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import static org.apache.spark.sql.functions.col;

public class HousePriceModel {
  public static void main(String[] args) throws InterruptedException {
    Logger.getLogger("org.apache").setLevel(Level.WARN);
    SparkSession spark = SparkSession
       .builder()
       .appName("House Price Analysis")
       .master("local[*]")
       .getOrCreate();

    Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
       .csv("src/main/resources/kc_house_data.csv");
//    ds.show();
//    ds.printSchema();
//    System.out.println(ds.count());

    // indexing non numeric columns
    String[] nonNumericFeatureColumn = new String[]{"condition", "grade", "zipcode"};
    for(String col : nonNumericFeatureColumn) {
      StringIndexer stringIndexer = new StringIndexer();
      stringIndexer.setInputCol(col);
      stringIndexer.setOutputCol(col.concat("Index"));
      ds = stringIndexer.fit(ds).transform(ds);
    }

    OneHotEncoderEstimator encoder = new OneHotEncoderEstimator()
       .setInputCols(new String[]{"conditionIndex", "gradeIndex", "zipcodeIndex"})
       .setOutputCols(new String[]{"conditionVector", "gradeVector", "zipcodeVector"});
    ds = encoder.fit(ds).transform(ds);
    ds.describe().show();
    ds.show();
//------------------------------------------------------------------------------------------------------------------------------------------------------------

    ds = ds.withColumn("sqft_above_percentage", col("sqft_above").divide(col("sqft_living")));
    ds.show();
    String[] features = new String[]{"bedrooms", "bathrooms", "sqft_living", "sqft_above_percentage",
       "floors", "conditionVector", "gradeVector", "zipcodeVector", "waterfront"};

    VectorAssembler vectorAssembler = new VectorAssembler()
       .setInputCols(features)
       .setOutputCol("features");

    Dataset<Row> modelInput = vectorAssembler.transform(ds)
       .select(col("price"), col("features"))
       .withColumnRenamed("price", "label");
//------------------------------------------------------------------------------------------------------------------------------------------------------------

    Dataset<Row>[] randomSplit = modelInput.randomSplit(new double[]{0.8, 0.2});
    Dataset<Row> trainingAndTestData = randomSplit[0];
    trainingAndTestData.show();
    Dataset<Row> holdOutData = randomSplit[1];

    // Running and finding the best Model using different combination of paramMaps
    LinearRegression LinearRegression = new LinearRegression();
    ParamGridBuilder paramGridBuilder = new ParamGridBuilder();

    ParamMap[] paramMaps = paramGridBuilder.addGrid(LinearRegression.regParam(), new double[]{0.01, 0.1, 0.5})
       .addGrid(LinearRegression.elasticNetParam(), new double[]{0, 0.5, 1})
       .build();

    TrainValidationSplit trainValidationSplit = new TrainValidationSplit()
       .setEstimator(LinearRegression)
       .setEvaluator(new RegressionEvaluator().setMetricName("r2"))
       .setEstimatorParamMaps(paramMaps)
       .setTrainRatio(0.8);

    TrainValidationSplitModel trainValidationSplitModel = trainValidationSplit.fit(trainingAndTestData);
    LinearRegressionModel linearRegressionModel = (LinearRegressionModel) trainValidationSplitModel.bestModel();

    System.out.println("Training data - inear regression model R2: " + linearRegressionModel.summary().r2());
    System.out.println("Training data -linear regression model RMSE: " + linearRegressionModel.summary().rootMeanSquaredError());

//    linearRegressionModel.transform(testingData).show();

    System.out.println("Testing data -linear regression model R2: " + linearRegressionModel.evaluate(holdOutData).r2());
    System.out.println("Testing data -linear regression model RMSE: " + linearRegressionModel.evaluate(holdOutData).rootMeanSquaredError());
    System.out.println("------------------------------------------------------------------------------------");

    System.out.println("Model has intercept: " + linearRegressionModel.intercept());
    System.out.println("Model has coefficients: " + linearRegressionModel.coefficients());
    System.out.println("Reg Param: " + linearRegressionModel.getRegParam());
    System.out.println("ElasticNetParam Param: " + linearRegressionModel.getElasticNetParam());
  }
}
