package org.example.ml.linear_regression;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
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

public class MLPipeline {

  public static void main(String[] args) {
    {
      Logger.getLogger("org.apache").setLevel(Level.WARN);
      SparkSession spark = SparkSession
         .builder()
         .appName("House Price Analysis")
         .master("local[*]")
         .getOrCreate();

      Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
         .csv("src/main/resources/kc_house_data.csv");
      ds = ds.withColumn("sqft_above_percentage", col("sqft_above").divide(col("sqft_living")))
         .withColumnRenamed("price", "label");
      Dataset<Row>[] randomSplit = ds.randomSplit(new double[]{0.8, 0.2});
      Dataset<Row> trainingAndTestData = randomSplit[0];
      Dataset<Row> holdOutData = randomSplit[1];

//    ds.show();
//    ds.printSchema();
//    System.out.println(ds.count());
//      ds.describe().show();

      //------------------------------------------------------------------------------------------------------------------------------------------------------------

      // indexing non numeric columns
// For "condition"
      StringIndexer conditionIndexer = new StringIndexer();
      conditionIndexer.setInputCol("condition");
      conditionIndexer.setOutputCol("conditionIndex");

// For "grade"
      StringIndexer gradeIndexer = new StringIndexer();
      gradeIndexer.setInputCol("grade");
      gradeIndexer.setOutputCol("gradeIndex");

// For "zipcode"
      StringIndexer zipcodeIndexer = new StringIndexer();
      zipcodeIndexer.setInputCol("zipcode");
      zipcodeIndexer.setOutputCol("zipcodeIndex");

      OneHotEncoderEstimator encoder = new OneHotEncoderEstimator()
         .setInputCols(new String[]{"conditionIndex", "gradeIndex", "zipcodeIndex"})
         .setOutputCols(new String[]{"conditionVector", "gradeVector", "zipcodeVector"});

//------------------------------------------------------------------------------------------------------------------------------------------------------------

      String[] features = new String[]{"bedrooms", "bathrooms", "sqft_living", "sqft_above_percentage",
         "floors", "conditionVector", "gradeVector", "zipcodeVector", "waterfront"};

      VectorAssembler vectorAssembler = new VectorAssembler()
         .setInputCols(features)
         .setOutputCol("features");

//------------------------------------------------------------------------------------------------------------------------------------------------------------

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
//------------------------------------------------------------------------------------------------------------------------------------------------------------

      Pipeline pipeline = new Pipeline();
      pipeline.setStages(new PipelineStage[]{conditionIndexer, gradeIndexer, zipcodeIndexer, encoder, vectorAssembler, trainValidationSplit});
      PipelineModel pipelineModel = pipeline.fit(trainingAndTestData);
      TrainValidationSplitModel trainValidationSplitModel = (TrainValidationSplitModel) pipelineModel.stages()[5];
      LinearRegressionModel linearRegressionModel = (LinearRegressionModel) trainValidationSplitModel.bestModel();
//
      holdOutData = pipelineModel.transform(holdOutData).drop(col("prediction"));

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
}
