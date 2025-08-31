package org.example.ml.linear_regression;

import org.apache.log4j.Level;
import org.apache.log4j.Logger;
import org.apache.spark.ml.feature.OneHotEncoder;
import org.apache.spark.ml.feature.OneHotEncoderEstimator;
import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.regression.LinearRegression;
import org.apache.spark.ml.regression.LinearRegressionModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import static org.apache.spark.sql.functions.col;

/*
Building a LinearRegression
 */
public class GymCompetitorsModelNonNumericFeature {

  public static void main(String[] args) {

    Logger.getLogger("org.apache").setLevel(Level.WARN);
    SparkSession spark = SparkSession
       .builder()
       .appName("Java Spark ML basic-GymCompetitors")
       .master("local[*]")
       .getOrCreate();

    Dataset<Row> ds = spark.read().option("header", true).option("inferSchema", "true")
       .csv("src/main/resources/GymCompetition.csv");
    ds.show();
    ds.printSchema();

    // Indexing non-numeric column  - Gender
    StringIndexer genderIndexer = new StringIndexer();
    genderIndexer.setInputCol("Gender");
    genderIndexer.setOutputCol("GenderIndex");
    ds = genderIndexer.fit(ds).transform(ds);

    OneHotEncoderEstimator encoder = new OneHotEncoderEstimator();
    encoder.setInputCols(new String[]{"GenderIndex"});
    encoder.setOutputCols(new String[]{"GenderVector"});
    ds = encoder.fit(ds).transform(ds);

    VectorAssembler vectorAssembler = new VectorAssembler();
    vectorAssembler.setInputCols(new String[]{"Age", "Height", "Weight", "GenderVector"})
       .setOutputCol("features");

    Dataset<Row> dsWithFeatures = vectorAssembler.transform(ds);

    Dataset<Row> modelInputData = dsWithFeatures.select(col("NoOfReps").as("label"), col("features"));

    modelInputData.show();

    LinearRegression linearRegression = new LinearRegression();
    LinearRegressionModel linearRegressionModel = linearRegression.fit(modelInputData);
    System.out.println("Model has intercept: " + linearRegressionModel.intercept());
    System.out.println("Model has coefficients: " + linearRegressionModel.coefficients());

    // verifying on existing model to check correctness of model

    linearRegressionModel.transform(modelInputData).show();
  }
}
